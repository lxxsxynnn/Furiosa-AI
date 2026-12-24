from torch.utils.data import Dataset, DataLoader

# 커스텀 데이터셋 - Dataset을 상속해 __init__, __len__, __getitem__ 구현

# 1. 커스텀 데이터셋 정의
class MyDataset(Dataset):
    def __init__(self):
        self.x = [[1.0], [2.0], [3.0], [4.0], [5.0]]
        self.y = [0, 1, 0, 1, 0]

    def __len__(self):      # 필수, 전체 데이터 개수 반환
        return len(self.x)

    def __getitem__(self, index):   # 필수, 개별 샘플 반환
        return self.x[index], self.y[index]

# 2. 인스턴스 생성
dataset = MyDataset()

# 3. DataLoader에 넣기
loader = DataLoader(dataset, batch_size=2, shuffle=True)

# 4. 출력
for batch_idx, (xb, yb) in enumerate(loader):
    print("==== 배치 :", batch_idx, "================")
    print("x :", xb)    # 리스트에 한 겹 싸여서 나오고 dtype은 float64   => 모델에 바로 못 넣음
    print("y :", yb)
