clc;clear;format compact;close all;tic
rng('default')
%% 数据预处理
load emd_data
imf=u;

c=size(imf,1);
pre_result=[];
true_result=[];
%% 对每个分量建模
for i=1:c
disp(['对第',num2str(i),'个分量建模'])
[x,y]=data_process(imf(i,:),24);
%归一化
[xs,mappingx]=mapminmax(x',0,1);x=xs';
[ys,mappingy]=mapminmax(y',0,1);y=ys';
%划分数据
n=size(x,1);
m=round(n*0.7);%前70%训练，对最后30%进行预测
XTrain=x(1:m,:)';
XTest=x(m+1:end,:)';
YTrain=y(1:m,:)';
YTest=y(m+1:end,:)';

numFeatures = size(XTrain,1);
numResponses = 1;
numHiddenUnits = 200;
layers = [ ...
    sequenceInputLayer(numFeatures)
    lstmLayer(numHiddenUnits)
    fullyConnectedLayer(numResponses)
    regressionLayer];
options = trainingOptions('adam', ...
    'MaxEpochs',200, ...
    'GradientThreshold',1, ...
    'InitialLearnRate',0.005, ...
    'LearnRateSchedule','piecewise', ...
    'LearnRateDropPeriod',125, ...
    'LearnRateDropFactor',0.2, ...
    'Verbose',0);
net = trainNetwork(XTrain,YTrain,layers,options);
numTimeStepsTest = size(XTest,2);
for i = 1:numTimeStepsTest
    [net,YPred(:,i)] = predictAndUpdateState(net,XTest(:,i),'ExecutionEnvironment','cpu');
end

% 反归一化
pre_value=mapminmax('reverse',YPred,mappingy);
true_value=mapminmax('reverse',YTest,mappingy);
pre_result=[pre_result;pre_value];
true_result=[true_result;true_value];
end
%% 各分量预测的结果相加
true_value=sum(true_result);
predict_value=sum(pre_result);
save 结果/emd_lstm predict_value true_value

%%
load 结果/emd_lstm
disp('结果分析')
rmse=sqrt(mean((true_value-predict_value).^2));
disp(['根均方差(RMSE)：',num2str(rmse)])

mae=mean(abs(true_value-predict_value));
disp(['平均绝对误差（MAE）：',num2str(mae)])

mape=mean(abs(true_value-predict_value)/true_value);
disp(['平均相对百分误差（MAPE）：',num2str(mape*100),'%'])

errors = predict_value - true_value;    %实际值与预测值的误差
max_error = max(abs(errors));

fprintf('\n')
figure     %正常预测图
plot(true_value,'-*','linewidth',3)
hold on
plot(predict_value,'-s','linewidth',3)
legend('实际值','预测值');
grid on;
title('EMD-LSTM');

% 转换为scatter3实现（100%可靠）   %气泡图强制实现
sz = rescale(abs(errors), 20, 100);  % 气泡大小
c = rescale(abs(errors), 1, 64);     % 映射到colormap索引

figure;
scatter3(true_value, predict_value, zeros(size(true_value)), sz, c, 'filled');
colormap(jet(64));  % 明确指定64级颜色
clim([1 64]);       % 匹配colormap索引
view(2);            % 2D视图
colorbar('Ticks', linspace(1,64,5), 'TickLabels', num2str(linspace(0,max(abs(errors)),5)'));


%figure;     %气泡图

%assert(any(abs(errors(:))) > 0, '所有误差值均为0！');

%bubblechart(true_value, predict_value, abs(errors)*1,'ColorVariable', abs(errors)); % 气泡大小与偏差绝对值成正比
%clim([0, max_error*1.05]);    %设置颜色范围
%xlabel('实际值');
%ylabel('预测值');
%title('实际值 vs 预测值(气泡大小表示偏差大小)');
%bubblesize([5 20]); % 设置气泡大小范围
%grid on;
%colorbar;

%colormap(parula);
%colorbar('FontSize', 9);
%set(gca, 'FontSize', 10, 'LineWidth', 1.2, 'Box', 'on');

%colormap(jet); % 使用更直观的颜色映射
%set(gca, 'FontSize', 10, 'LineWidth', 1.2); % 坐标轴字体和线宽调整

% 添加参考线（完美预测线）
%hold on;
%plot([min(true_value) max(true_value)], [min(true_value) max(true_value)], '--r', 'LineWidth', 1.5);
%legend('数据点', '完美预测', 'Location', 'best');