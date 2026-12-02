import torch

# no_grad가 뭘 바꾸는지 확인하기 - 값은 같고 grad_fn만 떨어짐
x = torch.tensor(2.0)
w = torch.tensor(3.0, requires_grad=True)
b = torch.tensor(1.0, requires_grad=True)

# 그냥 계산 - 그래프가 붙음
y1 = x * w + b      # x * w + b
print(y1)   # tensor(7., grad_fn=<AddBackward0>)

# no_grad 안에서 계산 - 그래프가 안 붙음
with torch.no_grad():
    y2 = x * w + b
print(y2)   # tensor(7.)

# 값은 같고 붙어 있는 것만 다름
print(y1.requires_grad, y1.grad_fn)
print(y2.requires_grad, y2.grad_fn)

# 역전파가 되는지
y1.backward()           # grad_fn을 타고 거슬러 올라가며 .grad를 채움
print(w.grad, b.grad)   # dy/dw = x, dy/db = 1
# y2.backward()         # RuntimeError: element 0 of tensors does not require grad and does not have a grad_fn