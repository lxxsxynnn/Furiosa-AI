import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error
import random
from torch.utils.data.dataset import TensorDataset, Dataset
from torch.utils.data import DataLoader

# import warnings
# warnings.filterwarnings('ignore')
##################### 랜덤 고정 #####################
SEED = 333
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
####################################################

# 커스텀 데이터셋 - 넷플릭스 주가를 timesteps로 잘라 LSTM에 넣기
USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device('cuda' if USE_CUDA else 'cpu')
print('torch', torch.__version__, ', using device: ', DEVICE)

# 1. 데이터
path = './_data/netflix/'
train_csv = pd.read_csv(path + 'train.csv')
test_csv = pd.read_csv(path + 'test.csv')
print(train_csv)    # Date  Open  High  Low    Volume  Close    [967 rows x 6 columns]
print(train_csv.info())
'''
<class 'pandas.DataFrame'>
RangeIndex: 967 entries, 0 to 966
Data columns (total 6 columns):
 #   Column  Non-Null Count  Dtype
---  ------  --------------  -----
 0   Date    967 non-null    str  
 1   Open    967 non-null    int64
 2   High    967 non-null    int64
 3   Low     967 non-null    int64
 4   Volume  967 non-null    int64
 5   Close   967 non-null    int64
dtypes: int64(5), str(1)
memory usage: 45.5 KB
None
'''
print(train_csv.describe())
'''
             Open        High         Low        Volume       Close
count  967.000000  967.000000  967.000000  9.670000e+02  967.000000
mean   223.923475  227.154085  220.323681  9.886233e+06  223.827301
std    104.455030  106.028484  102.549658  6.467710e+06  104.319356
min     81.000000   85.000000   80.000000  1.616300e+06   83.000000
25%    124.000000  126.000000  123.000000  5.638150e+06  124.000000
50%    194.000000  196.000000  192.000000  8.063300e+06  194.000000
75%    329.000000  332.000000  323.000000  1.198440e+07  327.500000
max    421.000000  423.000000  413.000000  5.841040e+07  419.000000
'''

# 01. x y 합치기
class Custom_Dataset(Dataset):
    def __init__(self, df, timesteps=30):
        self.train_csv = df

        self.x = self.train_csv.iloc[:, 1:4].to_numpy(np.float32)
        self.x =(self.x - np.min(self.x, axis=0)) / (np.max(self.x, axis=0) - np.min(self.x, axis=0))   # 스케일링(MinMax)

        self.y = self.train_csv['Close'].to_numpy(np.float32).reshape(-1, 1)   # 모델 출력 (N, 1)에 맞춤
        self.timesteps = timesteps

    def __len__(self):
        return len(self.x) - self.timesteps
        # +1을 하지 않는 이유: 마지막 시점의 다음날을 데이터의 정답으로 사용 예정

    def __getitem__(self, idx):
        x = self.x[idx : idx + self.timesteps]  # 0~29번째
        y = self.y[idx + self.timesteps]        # 30번째
        return x, y


custom_dataset = Custom_Dataset(df=train_csv, timesteps=30)
train_loader = DataLoader(custom_dataset, batch_size=32, shuffle=True)

for batch_idx, (xb, yb) in enumerate(train_loader):
    print("======== Batch: ", batch_idx, "=========")
    print("x: ", xb.shape)
    print("y: ", yb.shape)
    break

'''
======== Batch:  0 =========
x:  torch.Size([32, 30, 3])
y:  torch.Size([32])
'''

# 2. 모델 구성
class LSTM(nn.Module):
    def __init__(self):
        super().__init__()
                            # unit      timesteps, input_dim
        # model.add(LSTM(64, input_shape=(30, 3)))
        self.lstm_layer1 = nn.LSTM(
            input_size=3,   # input_dim, 한 시점에 들어가는 특성 수
            hidden_size=64, # 아웃풋 노드의 개수(unit)
            batch_first=True    # 입력을 (N, timesteps, input_dim)으로 받음. 기본값 False는 (timesteps, N, input_dim)
            # True: (batch, timesteps, input_dim)
            # False: (timesteps, batch, input_dim)
        )   # timesteps는 인자로 없음. 들어온 데이터 길이를 따름
        # 파라미터 17,664개 = 4 x (64 x (3 + 64) + 64 + 64). 게이트가 4개라 가중치도 4벌
        # self.lstm_layer1 = nn.LSTM(3, 64, batch_first=True)
        self.fc1 = nn.Linear(64, 16)
        self.fc2 = nn.Linear(16, 8)
        self.fc3 = nn.Linear(8, 1)
        self.relu = nn.ReLU()

    # n, 30, 3
    def forward(self, x):
        x, _ = self.lstm_layer1(x)  # 반환값이 2개인 건 같음 / 두 번째가 nn.RNN은 h_n 하나, nn.LSTM은 (h_n, c_n) 튜플
        # x = x.reshape(-1, 30 * 64)  # 모든 시점을 펴서 쓰려면
        x = x[:, -1, :] # 마지막 시점(30일째)의 히든 스테이트만 사용
        x = self.fc1(x)
        x = self.fc2(x)
        x = self.relu(x)
        x = self.fc3(x)
        return (x)

model = LSTM().to(DEVICE)

from torchinfo import summary
summary(model, (10, 30, 3))

# 3. 컴파일, 훈련
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.0009)

def train(model, criterion, optimizer, loader):
    model.train()
    total_loss = 0

    for x_batch, y_batch in loader:
        x_batch, y_batch = x_batch.to(DEVICE), y_batch.to(DEVICE)    # 커스텀 데이터셋은 cpu로 내놓음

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
            x_batch, y_batch = x_batch.to(DEVICE), y_batch.to(DEVICE)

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

print('Final loss: ', final_loss)   # Final loss:  15.208761850992838
print('R2 score: ', r2)             # R2 score:  0.9985828399658203

#### 데이터 하나 예측 - 마지막 30일로 다음날 종가
x_predict = custom_dataset.x[-30:]  # (30, 3)   => 스케일링된 Open, High, Low
x_predict = torch.tensor(x_predict, dtype=torch.float32).unsqueeze(0).to(DEVICE)   # (1, 30, 3)

model.eval()
with torch.no_grad():   # evaluate()의 with 블록을 벗어났으므로 다시 걺
    result = model(x_predict)

print('다음날 종가 예측: ', result.item())    # 다음날 종가 예측:  282.6535949707031
