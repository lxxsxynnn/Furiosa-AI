import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

# 이진분류 - 마지막 층에 nn.Sigmoid(), 손실은 nn.BCELoss()
USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device('cuda' if USE_CUDA else 'cpu')
print('torch: ', torch.__version__, ', using device: ', DEVICE) # torch:  2.15.0+cu132 , using device:  cuda

# 1. 데이터
# x, y = load_breast_cancer(return_X_y=True)
datasets = load_breast_cancer()
x = datasets.data
y = datasets.target
x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size=0.7, random_state=123,
    stratify=y,
)

scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

x_train = torch.tensor(x_train, dtype=torch.float32).to(DEVICE)
x_test = torch.tensor(x_test, dtype=torch.float32).to(DEVICE)
y_train = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1).to(DEVICE)
y_test = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1).to(DEVICE)

print("================================================")
print(x_train.dtype)                # torch.float32
print(x_train.shape, y_train.shape) # torch.Size([398, 30]) torch.Size([398, 1])
print(x_test.size(), y_test.size()) # torch.Size([171, 30]) torch.Size([171, 1])
print(type(x_train))                # <class 'torch.Tensor'>
print("================================================")

# 2. 모델 구성
model = nn.Sequential(
    nn.Linear(30, 64),
    nn.ReLU(),
    nn.Linear(64, 32),
    nn.ReLU(),
    nn.Linear(32, 32),
    nn.SiLU(),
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
print('acc_score: ', acc_score) # acc_score:  0.9707602339181286