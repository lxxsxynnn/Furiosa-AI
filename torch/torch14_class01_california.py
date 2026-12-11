import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import r2_score
import random
##################### 랜덤 고정 #####################
SEED = 333
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
####################################################

# 모델을 클래스로 - california dataset
USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device('cuda' if USE_CUDA else 'cpu')
print('torch', torch.__version__, ', using device: ', DEVICE)

# 1. 데이터
datasets = fetch_california_housing()
x = datasets.data
y = datasets.target

x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size=0.8, shuffle=True, random_state=121,
    # stratify=y,
)

scaler = RobustScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

x_train = torch.tensor(x_train, dtype=torch.float32).reshape(-1, 1, 4, 2).to(DEVICE)   # Conv2d는 (N, C, H, W)를 받음
x_test = torch.tensor(x_test, dtype=torch.float32).reshape(-1, 1, 4, 2).to(DEVICE)
y_train = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1).to(DEVICE)
y_test = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1).to(DEVICE)

print(x_train.shape)    # torch.Size([18576, 8])
print(x_test.shape)     # torch.Size([2064, 8])
print(y_train.shape)    # torch.Size([18576, 1])
print(y_test.shape)     # torch.Size([2064, 1])

# 2. 모델 구성
class Model(nn.Module):
# def model(input_dim, output_dim):
    # 사용할 레이어 정의
    def __init__(self, input_dim, output_dim):
        super().__init__()
        # super(Model, self).__init__()
        self.conv2d1 = nn.Conv2d(input_dim, 64, (2, 2), padding='same')
        self.conv2d2 = nn.Conv2d(64, 128, (2, 2), padding='same')
        self.conv2d3 = nn.Conv2d(128, 64, (2, 2), padding='same')
        self.conv2d4 = nn.Conv2d(64, 32, (2, 2), padding='same')
        self.conv2d5 = nn.Conv2d(32, 10, (2, 2), padding='same')
        self.gap2D = nn.AdaptiveAvgPool2d(1)   # 출력 크기를 1x1로 맞춤 = GlobalAveragePooling2D
        self.flatten = nn.Flatten()
        self.dropout1 = nn.Dropout(0.2)
        self.dropout2 = nn.Dropout(0.3)
        self.relu = nn.ReLU()
        self.linear = nn.Linear(10, output_dim)

    # 모델 구성
    def forward(self, x):
        x = self.conv2d1(x)
        x = self.relu(x)
        x = self.dropout1(x)
        x = self.conv2d2(x)
        x = self.relu(x)
        x = self.conv2d3(x)
        x = self.relu(x)
        x = self.dropout2(x)
        x = self.conv2d4(x)
        x = self.relu(x)
        x = self.conv2d5(x)
        x = self.relu(x)
        x = self.dropout1(x)
        x = self.gap2D(x)
        x = self.flatten(x)   # (N, 10, 1, 1) > (N, 10)
        x = self.linear(x)
        return(x)

model = Model(1, 1).to(DEVICE)   # 입력은 채널 수

# 3. 컴파일, 훈련
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

def train(model, criterion, optimizer, x, y):
    model.train()
    optimizer.zero_grad()
    hypothesis = model(x)
    loss = criterion(hypothesis, y)

    loss.backward()
    optimizer.step()

    return loss.item()

epochs = 1000

for epoch in range(1, epochs + 1):
    loss = train(model, criterion, optimizer, x_train, y_train)
    print('epochs: {}, loss: {}'.format(epoch, loss))

# 4. 평가, 예측
def evaluate(model, criterion, x, y):
    model.eval()

    with torch.no_grad():
        y_pred = model(x)
        loss2 = criterion(y_pred, y)
    return loss2.item()

fianl_loss = evaluate(model, criterion, x_test, y_test)
print('Final loss: ', fianl_loss)   # Final loss:  0.27703356742858887

y_predict = model(x_test)
print(y_predict[0])     # tensor([2.7980], device='cuda:0', grad_fn=<SelectBackward0>)

y_test = y_test.cpu().numpy()
y_predict = y_predict.detach().cpu().numpy()

r2 = r2_score(y_test, y_predict)
print(r2)  # r2_score:  0.7913121581077576