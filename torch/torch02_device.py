import torch

# 텐서를 GPU에 올리기 - .cuda()
a = torch.tensor([1., 2., 3.]).cuda()
b = torch.tensor([4., 5., 6.]).cuda()

c = a + b
print(a)    # tensor([1., 2., 3.], device='cuda:0')
print(b)    # tensor([4., 5., 6.], device='cuda:0')
print(c)    # tensor([5., 7., 9.], device='cuda:0')
print(c.device) # cuda:0