import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import r2_score
import random
from torch.utils.data import TensorDataset, DataLoader
from torchvision.datasets import MNIST

# import warnings
# warnings.filterwarnings('ignore')
##################### 랜덤 고정 #####################
SEED = 333
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
####################################################

# view와 reshape - 연속적이지 않은 텐서 펴기
USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device('cuda' if USE_CUDA else 'cpu')
print('torch', torch.__version__, ', using device: ', DEVICE)

# 1. 데이터
datasets = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])

x = np.array([[1, 2, 3], 
              [2, 3, 4], 
              [3, 4, 5], 
              [4, 5, 6], 
              [5, 6, 7], 
              [6, 7, 8], 
              [7, 8, 9], 
              ])
# 데이터가 적으므로 직접 구현
# [8, 9, 10] 부터는 뒤에 예측할 값이 없으므로 x에 추가하지 않음

y = np.array([4, 5, 6, 7, 8, 9, 10])

print(x.shape, y.shape) # (7, 3) (7,)

x = x.reshape(x.shape[0], x.shape[1], 1)
print(x.shape)  # (7, 3, 1)

#### 01. 토치로 바꾸기
x = torch.tensor(x, dtype=torch.float32).to(DEVICE)
y = torch.tensor(y, dtype=torch.float32).unsqueeze(1).to(DEVICE)
print(x.shape)  # torch.Size([7, 3, 1])

#### 02. x, y 합치기
from torch.utils.data import TensorDataset, DataLoader
train_set = TensorDataset(x, y)

#### 03. 배치 넣기
train_loader = DataLoader(train_set, batch_size=2, shuffle=False)

aaa = iter(train_loader)
bbb = next(aaa)
print(bbb)  # [tensor([[[1.], [2.], [3.]], [[2.], [3.], [4.]]], device='cuda:0'), tensor([[4.], [5.]], device='cuda:0')]

# 2. 모델 구성
class RNN(nn.Module):
    def __init__(self):
        super().__init__()
                            # unit      timesteps, input_dim
        # model.add(SimpleRNN(32, input_shape=(3, 1)))
        self.rnn_layer1 = nn.RNN(
            input_size=1,   # input_dim, 한 시점에 들어가는 특성 수
            hidden_size=32, # 아웃풋 노드의 개수(unit)
            batch_first=True    # 입력을 (N, timesteps, input_dim)으로 받음. 기본값 False는 (timesteps, N, input_dim)
            # True: (batch, timesteps, input_dim)
            # False: (timesteps, batch, input_dim)
        )   # timesteps는 인자로 없음. 들어온 데이터 길이를 따름
        # self.rnn_layer1 = nn.RNN(1, 32, batch_first=True)
        self.fc1 = nn.Linear(3 * 32, 16)
        self.fc2 = nn.Linear(16, 8)
        self.fc3 = nn.Linear(8, 1)
        self.relu = nn.ReLU()


    def forward(self, x):
        x, _ = self.rnn_layer1(x)   # rnn_layer1은 2개를 반환하기 때문에 변수를 1개만 선언하면 에러가 남 / 히든 스테이트도 있다는 걸 표시하기 위해 _로 받음

        # 1. reshape: 정상 동작 (view로 될 때는 view, 안 되면 복사)
        # x = x.reshape(-1, 3 * 32)   # (2, 3 * 32)
        
        # 2. view: 에러 발생
        # x = x.view(-1, 3 * 32)
        # RuntimeError: view size is not compatible with input tensor's size and stride (at least one dimension spans across two contiguous subspaces). Use .reshape(...) instead.
        # view는 메모리를 복사하지 않고 기존 저장소를 모양만 바꿔 다시 읽기 때문에, 저장 순서가 연속적이지 않으면 거부함
        # reshape는 그 경우 복사본을 만들어서 넘어감

        # 3. contiguous로 연속적인 메모리에 복사한 뒤 펴기
        x = x.contiguous()
        x = x.view(-1, 3 * 32)

        # x = x[:, -1, :] # h3만 사용
        x = self.fc1(x)
        x = self.fc2(x)
        x = self.relu(x)
        x = self.fc3(x)
        return (x)

model = RNN().to(DEVICE)

from torchinfo import summary
summary(model, (2, 3, 1))

# 3. 컴파일, 훈련
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.0009)

def train(model, criterion, optimizer, loader):
    model.train()
    total_loss = 0

    for x_batch, y_batch in loader:
        optimizer.zero_grad()
        hypothesis = model(x_batch)
        loss = criterion(hypothesis, y_batch)

        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(loader)

epochs = 1000

for epoch in range(1, epochs + 1):
    loss = train(model, criterion, optimizer, train_loader)
    print("epochs: {}, loss: {}".format(epoch, loss))

# 4. 평가, 예측
def evaluate(model, criterion, loader):
    model.eval()
    total_loss = 0

    y_predict = []
    y_test2 = []

    with torch.no_grad():
        for x_batch, y_batch in loader:
            y_pred = model(x_batch)
            loss2 = criterion(y_pred, y_batch)
            total_loss += loss2.item()

            y_predict.append(y_pred)
            y_test2.append(y_batch)

    y_predict = torch.cat(y_predict, dim=0)
    y_test = torch.cat(y_test2, dim=0)

    return total_loss/len(loader), y_predict.cpu().numpy(), y_test.cpu().numpy()

final_loss, y_predict, y_test2 = evaluate(model, criterion, train_loader)
r2 = r2_score(y_test2, y_predict)

print('Final loss: ', final_loss)   # Final loss:  0.00012014688036288135
print('R2 score: ', r2)             # R2 score:  0.9999696016311646

#### 데이터 하나 예측
x_predict = np.array([8, 9, 10])
x_predict = x_predict.reshape(1, 3, 1)  # (3,) -> (1, 3, 1)   => 샘플 1개, timesteps 3, input_dim 1
x_predict = torch.tensor(x_predict, dtype=torch.float32).to(DEVICE)

model.eval()
with torch.no_grad():   # evaluate()의 with 블록을 벗어났으므로 다시 걺
    result = model(x_predict)

print('[8, 9, 10] -> ', result.item())    # [8, 9, 10] ->  10.90506362915039
