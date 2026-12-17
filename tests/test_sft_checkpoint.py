import ast
import io
import unittest
from pathlib import Path
from types import SimpleNamespace
import torch

# Extract definitions to test them without launching training or downloading datasets.
source = ast.parse((Path(__file__).resolve().parents[1] / 'scripts/chat_sft.py').read_text())
fn = next(n for n in source.body if isinstance(n, ast.FunctionDef) and n.name == 'sft_data_generator_bos_bestfit')
class Tokenizer:
    def get_bos_token_id(self): return 0
    def render_conversation(self, conversation, max_tokens):
        ids = [0] + [conversation + 1] * (1 + conversation % (max_tokens - 1))
        return ids, [0] + [1] * (len(ids) - 1)

def environment(rank, world, resume=None):
    env = dict(torch=torch, args=SimpleNamespace(max_seq_len=16, device_batch_size=2, num_iterations=-1),
               train_dataset=list(range(53)), val_dataset=list(range(11)), tokenizer=Tokenizer(),
               ddp_rank=rank, ddp_world_size=world, device_type='cpu', device='cpu',
               resume_state=resume, train_data_state={}, last_step=False, approx_progress=0., current_epoch=1)
    exec(compile(ast.Module(body=[fn], type_ignores=[]), 'sft_generator', 'exec'), env)
    return env

def _check_data_resume():
    for world in (1, 2):
        for rank in range(world):
            env = environment(rank, world)
            gen = env['sft_data_generator_bos_bestfit']('train', buffer_size=5)
            for _ in range(3): x, y = next(gen)
            # Capture the prefetched batch and the generator state at the same boundary.
            buffer = io.BytesIO()
            torch.save(dict(data=env['train_data_state'], x=x, y=y), buffer)
            buffer.seek(0)
            saved = torch.load(buffer, weights_only=True)
            restored = environment(rank, world, saved)
            resumed_gen = restored['sft_data_generator_bos_bestfit']('train', buffer_size=5)
            assert torch.equal(saved['x'], x) and torch.equal(saved['y'], y)
            for _ in range(30):
                expected = next(gen)
                actual = next(resumed_gen)
                assert all(torch.equal(a, b) for a, b in zip(expected, actual))
                assert env['approx_progress'] == restored['approx_progress']
                assert env['last_step'] == restored['last_step']
                assert env['current_epoch'] == restored['current_epoch']


def _check_checkpoint_roundtrip():
    # Exercise the actual checkpoint branch with a tiny CPU model.
    loop = next(n for n in source.body if isinstance(n, ast.While))
    branch = next(n for n in loop.body if isinstance(n, ast.If) and 'args.save_every' in ast.unparse(n.test))
    import os, json, tempfile
    from nanochat.checkpoint_manager import save_checkpoint
    with tempfile.TemporaryDirectory() as directory:
        model = torch.nn.Linear(2, 2)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
        optimizer.zero_grad(); model(torch.ones(1,2)).sum().backward(); optimizer.step()
        env = dict(os=os, json=json, torch=torch, args=SimpleNamespace(save_every=50, model_tag=None, max_seq_len=16),
                   step=50, resume_step=None, last_step=False, base_dir=directory, depth=1, ddp_rank=0,
                   ddp=False, ddp_world_size=1, master_process=True, device_type='cpu', device='cpu', scaler=None,
                   train_data_state={}, x=torch.ones(2, 2), y=torch.ones(2, 2), progress=.25, current_epoch=1,
                   min_val_bpb=1.1, smooth_train_loss=.5, total_training_time=20., orig_model=model,
                   optimizer=optimizer, save_checkpoint=save_checkpoint, val_bpb=1.2, tokenizer=SimpleNamespace(get_vocab_size=lambda:32),
                   model=SimpleNamespace(config=SimpleNamespace(n_head=1,n_kv_head=1,n_embd=2,window_pattern='L')),
                   user_config={})
        exec(compile(ast.Module(body=[branch], type_ignores=[]), 'sft_save', 'exec'),env)
        checkpoint=Path(directory)/'chatsft_checkpoints/d1'
        assert (checkpoint/'ready_000050.json').exists()
        state=torch.load(checkpoint/'state_000050_rank0.pt', weights_only=True)
        assert state['progress']==.25
        restored_model=torch.nn.Linear(2,2)
        restored_model.load_state_dict(torch.load(checkpoint/'model_000050.pt', weights_only=True))
        restored_optimizer=torch.optim.AdamW(restored_model.parameters())
        restored_optimizer.load_state_dict(torch.load(checkpoint/'optim_000050_rank0.pt', weights_only=True))
        for m,o in ((model,optimizer),(restored_model,restored_optimizer)):
            o.zero_grad(); m(torch.ones(1,2)).sum().backward(); o.step()
        assert all(torch.equal(a,b) for a,b in zip(model.parameters(),restored_model.parameters()))


class TestSFTCheckpoint(unittest.TestCase):
    def test_data_resume(self):
        _check_data_resume()

    def test_checkpoint_roundtrip(self):
        _check_checkpoint_roundtrip()


if __name__ == "__main__":
    unittest.main()
