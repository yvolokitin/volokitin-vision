"""full_precision(): TF32 off inside, nothing changed outside, from many starting states.

Run in a process of its own. PyTorch keeps an unset state for cuDNN
convolutions that no call can write back, so this must not share a process
with other tests. The states are built and read through the table behind
torch.backends, because some of its attributes do not write the level they
are named after.

    python tests/precision_states.py
    VV_PRECISION_MATRIX=full python tests/precision_states.py
"""
import itertools
import os

# This standalone test needs PyTorch's default initial state. The matrix
# exercises explicit high/medium settings after checking the defaults.
if __name__ == "__main__":
    os.environ.pop("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", None)

import torch

from volokitin_vision.detectors.field.v04 import coco

full = os.environ.get("VV_PRECISION_MATRIX") == "full"
cudnn, matmul = torch.backends.cudnn, torch.backends.cuda.matmul
current = hasattr(matmul, "fp32_precision")


def read(call):
    try:
        return call()
    except RuntimeError:
        return "refused"


def older():
    return (read(lambda: cudnn.allow_tf32), read(lambda: matmul.allow_tf32), read(torch.get_float32_matmul_precision))


def check(label, view, inside):
    """Enter the block once normally and once with an exception. The view must not change."""
    before = view()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        for fail in (False, True):
            try:
                with coco.full_precision():
                    inside(label)
                    assert not torch.is_autocast_enabled("cpu"), label
                    if fail:
                        raise KeyError("stop")
            except KeyError:
                pass
            assert torch.is_autocast_enabled("cpu"), label
            after = view()
            if after != before:
                where = "an exception" if fail else "the block"
                raise AssertionError(f"{label}: state changed after {where}:\n{before[:2]}\n{after[:2]}")


count = 0
if current:
    get, put = torch._C._get_fp32_precision_getter, torch._C._set_fp32_precision_setter
    TOP, CUDA, ONEDNN = ("generic", "all"), ("cuda", "all"), ("mkldnn", "all")
    operators = [(backend, op) for backend in ("cuda", "mkldnn") for op in ("conv", "rnn", "matmul")]
    tops, cudas, ones = ("none", "ieee", "tf32", "bf16"), ("none", "ieee", "tf32"), ("none", "ieee", "bf16")

    def view():
        """Everything observable: move the three parent levels through their values, then put them back."""
        top = get(*TOP)  # this level reports only its own value
        seen, own = [], {}
        for key in (CUDA, ONEDNN):
            reads = []
            for value in tops:
                put(*TOP, value)
                reads.append(get(*key))
            put(*TOP, top)
            own[key] = reads[0] if len(set(reads)) == 1 else "none"
            seen.append(tuple(reads))
        for t, c, m in itertools.product(tops, cudas, ones):
            put(*TOP, t), put(*CUDA, c), put(*ONEDNN, m)
            seen.append(tuple(get(*key) for key in operators) + older())
        put(*TOP, top), put(*CUDA, own[CUDA]), put(*ONEDNN, own[ONEDNN])
        return [top, own[CUDA], own[ONEDNN]] + seen

    def inside(label):
        assert coco.tf32_disabled(), label
        assert [get(*key) for key in operators] == ["ieee"] * 6, label
        assert coco.precision_in_force("cpu") == "FP32", label
        # cuBLAS compares both views of the matmul setting and refuses to run when they differ.
        assert older()[1:] == (False, "highest"), (label, older())

    def build(flag, name, top, cuda_all, conv, rnn, mm, one_all, one_mm):
        torch.set_float32_matmul_precision("highest")
        put("cuda", "matmul", "none"), put("mkldnn", "matmul", "none")  # as in a new process
        if flag != "keep":
            cudnn.allow_tf32 = flag
        if name != "keep":
            torch.set_float32_matmul_precision(name)
        put(*TOP, top), put(*CUDA, cuda_all), put(*ONEDNN, one_all)
        for key, value in ((("cuda", "conv"), conv), (("cuda", "rnn"), rnn), (("cuda", "matmul"), mm),
                           (("mkldnn", "matmul"), one_mm)):
            if value != "keep":
                put(*key, value)

    names = ("keep", "highest", "high", "medium")
    values = ("keep", "none", "ieee", "tf32")
    pristine = view()
    # The public attributes this module relies on write the level they name.
    torch.backends.fp32_precision = "ieee"
    cudnn.fp32_precision = "tf32"
    assert (get(*TOP), get(*CUDA)) == ("ieee", "tf32")
    put(*TOP, "none"), put(*CUDA, "none")
    assert view() == pristine

    # The case from the review: a parent asks for TF32 around the block.
    put(*TOP, "tf32")
    with coco.full_precision():
        assert coco.tf32_disabled()
    assert get(*TOP) == "tf32" and not coco.tf32_disabled()
    put(*TOP, "none")
    assert view() == pristine, "a parent setting around the block leaked into the levels below"
    assert (matmul.fp32_precision, torch.get_float32_matmul_precision()) == ("none", "highest")

    # First the states that leave the cuDNN convolution levels as a new process has them.
    grid = itertools.product(names, tops, cudas, values, ones if full else ("none", "bf16"),
                             ("keep", "none", "ieee", "bf16") if full else ("keep", "bf16"))
    for name, top, cuda_all, mm, one_all, one_mm in grid:
        state = ("keep", name, top, cuda_all, "keep", "keep", mm, one_all, one_mm)
        build(*state)
        check(state, view, inside)
        count += 1
    # The oneDNN convolution and RNN levels with values of their own.
    for conv, rnn, top, one_all in itertools.product(ones, ones if full else ("none", "bf16"), tops, ones):
        state = ("keep", "keep", top, "none", "keep", "keep", "keep", one_all, "keep")
        build(*state)
        put("mkldnn", "conv", conv), put("mkldnn", "rnn", rnn)
        check(state + (conv, rnn), view, inside)
        count += 1
    put("mkldnn", "conv", "none"), put("mkldnn", "rnn", "none")
    build("keep", "keep", "none", "none", "keep", "keep", "keep", "none", "none")
    assert view() == pristine, "the unset cuDNN levels did not survive"

    # Then the states with values written to those levels, also through the older flag.
    for flag, conv, rnn in itertools.product(("keep", True, False), values, values if full else ("keep", "ieee")):
        if flag == conv == rnn == "keep":
            continue
        grid = itertools.product(names if full else ("keep", "high"), tops, cudas, values if full else ("keep", "tf32"),
                                 ("none", "bf16") if full else ("none",))
        for name, top, cuda_all, mm, one_mm in grid:
            state = (flag, name, top, cuda_all, conv, rnn, mm, "none", one_mm)
            build(*state)
            check(state, view, inside)
            count += 1
else:
    def inside(label):
        assert coco.tf32_disabled(), label
        assert older() == (False, False, "highest"), (label, older())

    for flag, name in itertools.product((True, False), ("highest", "high", "medium")):
        cudnn.allow_tf32 = flag
        torch.set_float32_matmul_precision(name)
        check((flag, name), older, inside)
        count += 1

print("torch", torch.__version__, "settings API" if current else "older flags", "states", count, "ok")
