import torch
from torch.utils.data import Dataset, DataLoader

# 커스텀 데이터셋 - __init__에서 한 번에 변환하고 매직 메서드 확인

x = [[1.0], [2.0], [3.0], [4.0], [5.0]]
y = [0, 1, 0, 1, 0]

# 1. 커스텀 데이터셋 정의
class MyDataset(Dataset):
    def __init__(self, x, y):
        self.x = torch.tensor(x, dtype=torch.float32)
        # self.y = torch.tensor(y, dtype=torch.long)    # 다중분류
        self.y = torch.tensor(y, dtype=torch.float32).reshape(-1, 1)    # 이진분류

    def __len__(self):      # 필수, 전체 데이터 개수 반환
        return len(self.x)

    def __getitem__(self, index):   # 필수, 개별 샘플 반환
        return self.x[index], self.y[index]
        # return torch.tensor(self.x[index]), torch.tensor(self.y[index])

# 2. 인스턴스 생성
dataset = MyDataset(x, y)

# 3. DataLoader에 넣기
loader = DataLoader(dataset, batch_size=2, shuffle=True)

# 4. 출력
for batch_idx, (xb, yb) in enumerate(loader):
    print("==== 배치 :", batch_idx, "================")
    print("x :", xb)
    print("y :", yb)    # 이진분류라 (2, 1) float32

# 5. 매직 메서드 확인
print("==================================================")
print(dataset[2])               # (tensor([3.]), tensor([0.]))
print(dataset.__getitem__(2))   # (tensor([3.]), tensor([0.]))   => 대괄호가 __getitem__을 부름
print(len(dataset))             # 5
print(dataset.__len__())        # 5   => len()이 __len__을 부름
