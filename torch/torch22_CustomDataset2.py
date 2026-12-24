import torch
from torch.utils.data import Dataset, DataLoader, TensorDataset

# 커스텀 데이터셋 - 같은 데이터를 TensorDataset으로 바꿔 비교

# 1. 커스텀 데이터셋 정의
# class MyDataset(Dataset):
#     def __init__(self):
#         self.x = [[1.0], [2.0], [3.0], [4.0], [5.0]]
#         self.y = [0, 1, 0, 1, 0]

#     def __len__(self):      # 필수, 전체 데이터 개수 반환
#         return len(self.x)

#     def __getitem__(self, index):   # 필수, 개별 샘플 반환
#         return self.x[index], self.y[index]

x = torch.tensor([[1.0], [2.0], [3.0], [4.0], [5.0]])
y = torch.tensor([0, 1, 0, 1, 0])

# 2. 인스턴스 생성
# dataset = MyDataset()
dataset = TensorDataset(x, y)   # 텐서로 들고 있으면 클래스를 만들지 않아도 됨

# 3. DataLoader에 넣기
loader = DataLoader(dataset, batch_size=2, shuffle=True)

# 4. 출력
for batch_idx, (xb, yb) in enumerate(loader):
    print("==== 배치 :", batch_idx, "================")
    print("x :", xb)    # (2, 1) 텐서에 float32
    print("y :", yb)
