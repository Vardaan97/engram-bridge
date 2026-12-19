"""CPU test with production dimensions and a small independent feature oracle."""
import torch
from torch.nn import functional as F

from memory import Reader
from reader2e import Combined


def test_reader():
    torch.set_num_threads(2)
    torch.manual_seed(311)
    # Expanded input avoids allocating a full production donor. The reader
    # materializes only the selected 5,120 rows of the frozen projection.
    w = torch.randn(25600, 1, dtype=torch.bfloat16).expand(-1, 6144)
    reader = Combined(2048, 128, w, torch.randn(4,5120))
    control = Reader(2048, 128, qwen_only=True, control_dim=5120)
    for m in (reader, control):
        assert sum(p.numel() for p in m.parameters() if p.requires_grad) == 14155784
    assert reader.keep == 4096 and reader.wkv.shape == (5120,6144)
    assert torch.equal(reader.selection,control.selection.view(5,-1)[:,:4096].flatten())
    assert torch.equal(reader.signs,control.signs.view(5,-1)[:,:4096].flatten())
    assert not reader.value.weight.count_nonzero()
    h = torch.randn(1,3,8192).bfloat16()
    f = torch.randn(1,3,24,256).bfloat16()
    mask = torch.tensor([[False,True,True]])
    y = reader(h,f,mask)
    assert torch.equal(y.view(torch.uint16), h.view(torch.uint16))
    y.float().sum().backward()
    grad = reader.value.weight.grad
    assert grad[:,:4096].norm()>0 and grad[:,4096:].norm()>0
    print('PASS 14,155,784 trainables, 4096+1024 columns, BF16 bit-exact zero init and live gradients')
    del control, reader, y, grad
    h = torch.randn(1,3,128)
    f = f.float()
    w, qk = torch.randn(100,6144), torch.randn(4,20)
    reader = Combined(32,4,w,qk)
    control = Reader(32,4,qwen_only=True,control_dim=20)
    q = (h.index_select(-1,control.selection)*control.signs).view(1,3,5,20)[...,:16]
    d = F.linear(f.flatten(-2),w).view(1,3,5,20)[...,::5]
    oracle = torch.cat([q,d*q.norm(dim=-1,keepdim=True)/d.norm(dim=-1,keepdim=True)/2],-1)
    torch.testing.assert_close(reader.banks(h,f),oracle,atol=1e-5,rtol=1e-5)
    assert torch.equal(reader.qk[:,16:], qk[:,::5]) and (reader.qk[:,:16]==1).all()
    with torch.no_grad():
        reader.value.weight.normal_()
        a, b = reader(h,f,mask),reader(h,-f,mask)
        assert torch.equal(a[~mask],h[~mask]) and not torch.equal(a[mask],b[mask])
        assert torch.equal(reader(h,None,None,bypass=True),h)
        assert torch.isfinite(reader(h,torch.zeros_like(f),mask)).all()
    print('PASS full wkv oracle, signed Qwen banks, selected donor gates, masking, bypass and row sensitivity')


if __name__ == '__main__':
    test_reader()
