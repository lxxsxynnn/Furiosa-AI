import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

# x도 y도 여러 열일 때 - 마지막 층을 nn.Linear(2, 2)로, item() 대신 tolist()
USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device('cuda' if USE_CUDA else 'cpu')
print('torch: ', torch.__version__, ', using device: ', DEVICE) # torch:  2.15.0+cu132 , using device:  cuda

# 1. 데이터
x = np.array([range(10), range(21, 31), range(201, 211)]).T
y = np.array([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
              [10, 9, 8, 7, 6, 5, 4, 3, 2, 1]]).transpose()

# 행렬 형태로 데이터를 변환해줘야 함
x = torch.FloatTensor(x).to(DEVICE)
print(x)
print(x.shape)  # torch.Size([10, 3])
print(x.size()) # torch.Size([10, 3])

y = torch.FloatTensor(y).to(DEVICE)
print(y.size()) # torch.Size([10, 2])

# 요즘에 주로 사용하는 방식
# x = torch.tensor(x, dtype=torch.float32)
# y = torch.tensor(y, dtype=torch.float32)
# print(x)
# print(x.size())

################ Standard Scaling ################
# x_mean = torch.mean(x)
# x_std = torch.std(x)
x_mean = x.mean(dim=0)
x_std = x.std(dim=0)
x = (x - x_mean) / x_std
##################################################

# 2. 모델 구성
# model = Sequential()
# model = add(Dense(1, input_dim=1)) # (output, input)
# model = nn.Linear(1, 1).to(DEVICE)   # 이부분 구성한 순간 w(작은 소숫점), b(0)가 생성됨
model = nn.Sequential(
    nn.Linear(3, 5),
    nn.Linear(5, 4),
    nn.Linear(4, 3),
    nn.Linear(3, 2),
    nn.Linear(2, 2),
).to(DEVICE)

# 3. 컴파일, 훈련
# model.compile(loss='mse', optimizer='adam')
criterion = nn.MSELoss()                                # loss = 'mse'에 해당
# optimizer = optim.Adam(model.parameters(), lr=0.009)   # optimizer='adam'에 해당
optimizer = optim.SGD(model.parameters(), lr=0.0099)

def train(model, criterion, optimizer, x, y):
    # model.train()     # 훈련 모드(default)
    optimizer.zero_grad()

    hypothesis = model(x)   # 예측값

    loss = criterion(hypothesis, y) # 원값과 예측값의 차이(loss=mse(), sigma(y-hypothesis)^2/n)
    ######### 여기까지가 순전파 #########

    loss.backward() # 기울기(gradient) 값까지만 계산

    optimizer.step()    # 가중치 갱신

    return loss.item()  # loss만 return하면 뒤에 자료형까지 같이 반환

epochs = 1000
for epoch in range(1, epochs + 1):
    loss = train(model, criterion, optimizer, x, y)
    print("epoch: {}, loss: {}".format(epoch, loss))

# 4. 평가, 예측
# loss = model.evaludate(x, y)
def evaluate(model, criterion, x, y):   # 추론 부분엔 가중치 갱신이 필요없음 - 순전파만(optimizer는 파라미터에 넣지 않음)
    model.eval()    # 평가 모드(Dropout, BatchNormalization 배제)

    with torch.no_grad():
        y_predict = model(x)
        loss2 = criterion(y, y_predict)#.cpu().numpy()   # 텐서가 나오는 자리에서 바로 꺼내도 됨 - 넘파이 배열에도 .item()이 있어 return은 그대로

    return loss2.item()

final_loss = evaluate(model, criterion, x, y)
print('Final Loss: ', final_loss)

# [[10, 31, 211]] 예측하기
with torch.no_grad():
    result = model((torch.Tensor([[10, 31, 211]]).to(DEVICE) - x_mean) / x_std)      # Final Loss:  2.877698079828406e-13
print('Predict of [[10, 31, 211]]: ', result)                                    # Predict of [[10, 31, 211]]:  tensor([[1.1000e+01, 5.9605e-07]], device='cuda:0')
# print('Predict of [[10, 31, 211]]: ', result.item())                             # item()은 값 하나짜리 텐서에만 적용되는 메서드
print('Predict of [[10, 31, 211]]: ', result.tolist())                           # Predict of [[10, 31, 211]]:  [[11.000000953674316, 5.960464477539062e-07]]

# detach() : 그래프에서 떼어냄 - grad_fn이 빠짐 (no_grad 안에서 만들면 필요 없음)
# cpu()    : CPU로 내림 - device 표시가 빠짐
# numpy()  : 넘파이 배열로 변환
# print('Predict of [[10, 31, 211]]: ', result.cpu().numpy())
# print('Predict of [[10, 31, 211]]: ', result.detach().cpu().numpy())   # no_grad를 안 쓸 때는 detach()부터
