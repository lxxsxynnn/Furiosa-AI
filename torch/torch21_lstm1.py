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

# LSTM - nn.RNN 자리에 nn.LSTM 넣기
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
class LSTM(nn.Module):
    def __init__(self):
        super().__init__()
                            # unit      timesteps, input_dim
        # model.add(LSTM(32, input_shape=(3, 1)))
        self.lstm_layer1 = nn.LSTM(
            input_size=1,   # input_dim, 한 시점에 들어가는 특성 수
            hidden_size=32, # 아웃풋 노드의 개수(unit)
            batch_first=True    # 입력을 (N, timesteps, input_dim)으로 받음. 기본값 False는 (timesteps, N, input_dim)
            # True: (batch, timesteps, input_dim)
            # False: (timesteps, batch, input_dim)
        )   # timesteps는 인자로 없음. 들어온 데이터 길이를 따름
        # 파라미터 4,480개 = nn.RNN 1,120개의 4배. 게이트가 4개라 가중치도 4벌
        # self.lstm_layer1 = nn.LSTM(1, 32, batch_first=True)
        self.fc1 = nn.Linear(32, 16)
        self.fc2 = nn.Linear(16, 8)
        self.fc3 = nn.Linear(8, 1)
        self.relu = nn.ReLU()


    def forward(self, x):
        x, _ = self.lstm_layer1(x)  # 반환값이 2개인 건 같음 / 두 번째가 nn.RNN은 h_n 하나, nn.LSTM은 (h_n, c_n) 튜플
        # x = x.reshape(-1, 3 * 32)   # (2, 3 * 32)
        x = x[:, -1, :] # h3만 사용
        x = self.fc1(x)
        x = self.fc2(x)
        x = self.relu(x)
        x = self.fc3(x)
        return (x)

model = LSTM().to(DEVICE)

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

print('Final loss: ', final_loss)   # Final loss:  2.4680321075720713e-05
print('R2 score: ', r2)             # R2 score:  0.9999933838844299

#### 데이터 하나 예측
x_predict = np.array([8, 9, 10])
x_predict = x_predict.reshape(1, 3, 1)  # (3,) -> (1, 3, 1)   => 샘플 1개, timesteps 3, input_dim 1
x_predict = torch.tensor(x_predict, dtype=torch.float32).to(DEVICE)

model.eval()
with torch.no_grad():   # evaluate()의 with 블록을 벗어났으므로 다시 걺
    result = model(x_predict)

print('[8, 9, 10] -> ', result.item())    # [8, 9, 10] ->  10.891521453857422
