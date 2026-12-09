import numpy as np
from tinygrad import Tensor, nn

kernel = np.arange(1, 10, dtype=np.float32).reshape(1, 1, 3, 3)
bias = np.array([0.25], np.float32)
kernel1 = np.arange(1, 4, dtype=np.float32).reshape(1, 1, 3)
sheet5 = np.arange(1, 26, dtype=np.float32).reshape(1, 1, 5, 5)
sheet4 = np.arange(1, 17, dtype=np.float32).reshape(1, 1, 4, 4)
line7 = np.arange(1, 8, dtype=np.float32).reshape(1, 1, 7)

def show(name, values):
    print(name, " ".join(f"{float(v):.7f}" for v in np.array(values).reshape(-1)))

def attempt(name, fn):
    try:
        show(name, fn())
    except Exception as e:
        line = str(e).splitlines()
        print(name, type(e).__name__, line[0] if line else "")

def loaded(conv, weight):
    conv.weight.assign(Tensor(weight))
    conv.bias.assign(Tensor(bias))
    return conv

attempt("五表步一", lambda: loaded(nn.Conv2d(1, 1, 3, stride=1, padding="same"), kernel)(Tensor(sheet5)).numpy())
attempt("五表步二", lambda: loaded(nn.Conv2d(1, 1, 3, stride=2, padding="same"), kernel)(Tensor(sheet5)).numpy())
attempt("四表步二", lambda: loaded(nn.Conv2d(1, 1, 3, stride=2, padding="same"), kernel)(Tensor(sheet4)).numpy())
attempt("四表膨胀", lambda: loaded(nn.Conv2d(1, 1, 3, stride=2, padding="same", dilation=2), kernel)(Tensor(sheet4)).numpy())
attempt("七格", lambda: loaded(nn.Conv1d(1, 1, 3, stride=2, padding="same"), kernel1)(Tensor(line7)).numpy())

def direct():
    return Tensor(sheet4).conv2d(Tensor(kernel), Tensor(bias), stride=2, padding="same").numpy()

attempt("直接", direct)

def graded():
    src = Tensor(sheet4)
    out = src.conv2d(Tensor(kernel), Tensor(bias), stride=2, padding="same")
    out.sum().backward()
    return src.grad.numpy()

attempt("梯度", graded)
