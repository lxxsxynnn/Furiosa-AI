# https://www.kaggle.com/competitions/santander-customer-transaction-prediction/data
import numpy as np
# pip install pandas
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

# csv로 읽은 데이터로 이진분류 - y는 Series라 .values로 넘김
USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device('cuda' if USE_CUDA else 'cpu')
print('torch: ', torch.__version__, ', using device: ', DEVICE) # torch:  2.15.0+cu132 , using device:  cuda

# 1. 데이터
path = "/home/torch01/study-torch/_data/kaggle_santander/"

train_scv = pd.read_csv(path + "train.csv", index_col=0)
test_scv = pd.read_csv(path + "test.csv", index_col=0)
submission_csv = pd.read_csv(path + "sample_submission.csv", index_col=0)

x = train_scv.drop(['target'], axis=1)
y = train_scv['target']

x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size=0.7, random_state=123,
    stratify=y,
)

scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

x_train = torch.tensor(x_train, dtype=torch.float32).to(DEVICE)
x_test = torch.tensor(x_test, dtype=torch.float32).to(DEVICE)
y_train = torch.tensor(y_train.values, dtype=torch.float32).unsqueeze(1).to(DEVICE)
y_test = torch.tensor(y_test.values, dtype=torch.float32).unsqueeze(1).to(DEVICE)

print("================================================")
print(x_train.dtype)                # torch.float32
print(x_train.shape, y_train.shape) # torch.Size([398, 30]) torch.Size([398, 1])
print(x_test.size(), y_test.size()) # torch.Size([171, 30]) torch.Size([171, 1])
print(type(x_train))                # <class 'torch.Tensor'>
print("================================================")

# 2. 모델 구성
model = nn.Sequential(
    nn.Linear(200, 256),
    nn.ReLU(),
    nn.Linear(256, 128),
    nn.ReLU(),
    nn.Linear(128, 64),
    nn.SiLU(),
    nn.Linear(64, 32),
    nn.CELU(),
    nn.Linear(32, 16),
    nn.Linear(16, 1),
    nn.Sigmoid(),
).to(DEVICE)

# 3. 컴파일, 훈련
criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

def train(model, criterion, optimizer, x, y):
    optimizer.zero_grad()

    hypothesis = model(x)

    loss = criterion(hypothesis, y)

    loss.backward()
    optimizer.step()

    return loss.item()

epochs = 1000

for epoch in range(1, epochs + 1):
    loss = train(model, criterion, optimizer, x_train, y_train)
    print("epochs: {}, loss: {}".format(epoch, loss))

# 4. 평가, 예측
def evaluate(model, criterion, x, y):
    model.eval()

    with torch.no_grad():
        y_pred = model(x)
        loss2 = criterion(y_pred, y)   # BCELoss는 (예측, 정답) 순서를 바꾸면 값이 달라짐

    return loss2.item()

final_loss = evaluate(model, criterion, x_test, y_test)
print('Final loss: ', final_loss)

y_pred = model(x_test).detach().cpu().numpy()
print(y_test.dtype) # torch.float32
print(y_pred.dtype) # float32

y_test = y_test.detach().cpu().numpy()
print(y_test.dtype)
print(y_pred[:20])  # 마지막 sigmoid가 0에서 1사이의 값으로 바꿔주기 때문에 round 처리 필요
y_pred = np.round(y_pred)
# exit()
acc_score = accuracy_score(y_test, y_pred)
print('acc_score: ', acc_score) # acc_score:  0.8658333333333333