clear;
close all;
clc;
%% 参数设置

%% 数据加载
%f=xlsread('215-风速数据.xls','B2706:B3449');
f=readmatrix('风速数据1.xlsx','Sheet', 'Sheet1', 'Range','F2:F8929');
u=emd(f);%emd
% 如果用eemd ceemd 则还有参数需要设置
Nstd = 0.02;
NR = 1;
MaxIter = 200;

% [u ,~]=eemd(f,Nstd,NR,MaxIter);%eemd
% [u ,~]=ceemd(f,Nstd,NR,MaxIter);%ceemd

K=size(u,1);

figure
subplot(K+1,1,1)
plot(f)
ylabel('原始')

for i=2:K+1
    subplot(K+1,1,i)
    plot(u(i-1,:))
    ylabel(['IMF',num2str(i-1)])
end
ylabel('res')
save emd_data u