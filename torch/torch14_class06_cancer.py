import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import accuracy_score
import random
##################### 랜덤 고정 #####################
SEED = 333
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
####################################################

# 모델을 클래스로 - cancer dataset
USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device('cuda' if USE_CUDA else 'cpu')
print('torch', torch.__version__, ', using device: ', DEVICE)

# 1. 데이터
datasets = load_breast_cancer()
x = datasets.data
y = datasets.target

x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size=0.8, shuffle=True, random_state=100,
    stratify=y,
)

scaler = RobustScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

x_train = torch.tensor(x_train, dtype=torch.float32).reshape(-1, 1, 10, 3).to(DEVICE)   # 특성 30개 = 10 x 3, Conv2d는 (N, C, H, W)
x_test = torch.tensor(x_test, dtype=torch.float32).reshape(-1, 1, 10, 3).to(DEVICE)
y_train = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1).to(DEVICE)
y_test = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1).to(DEVICE)

print(x_train.shape, x_test.size())     # torch.Size([455, 1, 10, 3]) torch.Size([114, 1, 10, 3])
print(y_train.shape, y_test.size())     # torch.Size([455, 1]) torch.Size([114, 1])

# 2. 모델 구성
class Model(nn.Module):
# def model(input_dim, output_dim):
    # 사용할 레이어 정의
    def __init__(self, input_dim, output_dim):
        super().__init__()
        # super(Model, self).__init__()
        self.conv2d1 = nn.Conv2d(input_dim, 100, (2, 2), padding='same')
        self.conv2d2 = nn.Conv2d(100, 200, (2, 2), padding='same')
        self.conv2d3 = nn.Conv2d(200, 100, (2, 2), padding='same')
        self.conv2d4 = nn.Conv2d(100, 50, (2, 2), padding='same')
        self.gap2D = nn.AdaptiveAvgPool2d(1)   # 출력 크기를 1x1로 맞춤 = GlobalAveragePooling2D
        self.flatten = nn.Flatten()
        self.dropout = nn.Dropout(0.2)
        self.relu = nn.ReLU()
        self.linear1 = nn.Linear(50, 10)
        self.linear2 = nn.Linear(10, output_dim)
        self.sigmoid = nn.Sigmoid()   # BCELoss는 0~1 사이 값을 받음

    # 모델 구성
    def forward(self, x):
        x = self.conv2d1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.conv2d2(x)
        x = self.dropout(x)
        x = self.conv2d3(x)
        x = self.conv2d4(x)
        x = self.dropout(x)
        x = self.gap2D(x)
        x = self.flatten(x)
        x = self.linear1(x)
        x = self.linear2(x)
        x = self.sigmoid(x)
        return(x)

model = Model(1, 1).to(DEVICE)   # 입력은 채널 수

# 3. 컴파일, 훈련
criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=0.0003)   # 0.01은 한쪽으로 주저앉음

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
print('Final loss: ', fianl_loss)   # Final loss:  0.06278421729803085

y_predict = model(x_test)
print(y_predict[0])     # tensor([0.9991], device='cuda:0', grad_fn=<SelectBackward0>)
y_predict = np.round(y_predict.detach().cpu().numpy())   # 시그모이드가 0~1을 내놓아 0.5로 자름
print(y_predict[0])     # [1.]

y_test = y_test.cpu().numpy()

acc = accuracy_score(y_test, y_predict)
print('accuracy_score: ', acc)  # accuracy_score:  0.9824561403508771