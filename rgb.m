clear; clc; close all;
%% 1. 系统参数与图像加载

[img, map] = imread('bed.tiff'); 
if ~isempty(map)
    img = ind2rgb(img, map);
end
if size(img, 3) >= 3
    img = double(img(:, :, 1:3)); 
elseif size(img, 3) == 1
    img = double(repmat(img, 1, 1, 3)); 
end

img = imresize(img, [768, 768]); 
[H, W, C] = size(img);
B = 8;               % patch size
N_B = B * B; 

sample_rates = 0.2:0.2:0.8;
recon_alg = 'Linprog'; 

%% 2. 获取二维稀疏变换基 Psi (修改为离散小波变换 DWT)
oldMode = dwtmode('status', 'nodisp');
dwtmode('per', 'nodisp');

wave_name = 'haar'; 
w_level = log2(B);  

[~, L] = wavedec(zeros(B, 1), w_level, wave_name);

Psi_1D = zeros(B, B);
for idx = 1:B
    c = zeros(B, 1);
    c(idx) = 1; 
    Psi_1D(:, idx) = waverec(c, L, wave_name); 
end

dwtmode(oldMode, 'nodisp');
Psi = kron(Psi_1D, Psi_1D); 

%% 3. 核心压缩与重构过程
figure('Name', '基于分块的CS重建(RGB)', 'Position', [100, 100, 1000, 300]);
subplot(1, length(sample_rates)+1, 1);
imshow(uint8(img)); 
title('Original RGB Image');

psnr_list = zeros(1, length(sample_rates));

for i = 1:length(sample_rates)
    M_B = floor(sample_rates(i) * N_B); % 每个块的测量数
    
    % 生成高斯观测矩阵 Phi (M_B x N_B)
    Phi = randn(M_B, N_B) / sqrt(M_B); 
    
    % 传感矩阵 A = Phi * Psi (M_B x N_B)
    A = Phi * Psi;
    
    img_rec = zeros(H, W, C); % 预分配重构RGB图像空间
    
    fprintf('使用分块 %s 算法, 采样率 %.1f:\n', recon_alg, sample_rates(i));
    
    if strcmp(recon_alg, 'Linprog')
        options = optimoptions('linprog', 'Display', 'none');
        f = ones(2*N_B, 1);
        Aeq = [A, -A];
        lb = zeros(2*N_B, 1);
    end
    
    % 分别对 R, G, B 三个通道独立进行压缩和重构
    for channel = 1:C
        fprintf('  处理通道 %d/3 进度: ', channel);
        
        % 提取当前通道并划分为非重叠块
        channel_img = img(:, :, channel);
        blocks = im2col(channel_img, [B, B], 'distinct'); 
        num_blocks = size(blocks, 2);
        blocks_rec = zeros(size(blocks));
        
        for k = 1:num_blocks
            if mod(k, 500) == 0
                fprintf('.'); 
            end
            
            x = blocks(:, k);     
            y = Phi * x;          
            
            switch recon_alg
                case 'Linprog'
                    beq = y;
                    uv = linprog(f, [], [], Aeq, beq, lb, [], options);
                    s_hat = uv(1:N_B) - uv(N_B+1:2*N_B);
                    
                case 'Lasso'
                    [s_hat_all, ~] = lasso(A, y, 'NumLambda', 1, 'Lambda', 1e-4);
                    s_hat = s_hat_all(:, 1);
                    
                case 'OMP'
                    s_hat = wmpalg('OMP', y, A, 'maxerr', {'L2', 1e-3});
            end
            
            blocks_rec(:, k) = Psi * s_hat;
        end
        
        % 将当前通道重构的块拼接成 2D 图像
        img_rec(:, :, channel) = col2im(blocks_rec, [B, B], [H, W], 'distinct');
        fprintf(' 完成!\n');
    end
    
    % 计算全彩图像的 PSNR
    psnr_list(i) = psnr(uint8(img_rec), uint8(img)); 
    
    % 显示重构图像
    subplot(1, length(sample_rates)+1, i+1);
    imshow(uint8(img_rec)); 
    title(sprintf('Sample rate: %.1f\nPSNR: %.2fdB', sample_rates(i), psnr_list(i)));
end

%% 4. 绘制 PSNR 曲线
figure('Name', 'RGB图像 PSNR vs 采样率 (分块CS)');
plot(sample_rates, psnr_list, '-bo', 'LineWidth', 2, 'MarkerSize', 8);
grid on;
xlabel('采样率 (M/N)');
ylabel('PSNR (dB)');
title(['彩色图像内置 ', recon_alg, ' 算法分块重建性能 (2D DWT基, 块大小 ', num2str(B), 'x', num2str(B), ')']);