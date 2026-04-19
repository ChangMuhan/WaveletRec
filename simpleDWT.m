img = imread('cameraman.tif'); 
img=imresize(img,4);
img = double(im2gray(img)) / 255; 

S = 25000; 

% 1. 进行二维小波变换
[C, L] = wavedec2(img, 3, 'haar');

% 2. 保留绝对值最大的前 S 个系数
[~, sortIndex] = sort(abs(C), 'descend');
C_sparse = zeros(size(C));
disp(size(C));
C_sparse(sortIndex(1:S)) = C(sortIndex(1:S));

% 3. 进行小波逆变换重建图像
img_reconstructed = waverec2(C_sparse, L, 'haar');

% 4. 绘图展示
figure('Position', [100, 100, 1000, 800]); % 调整窗口大小以便清晰显示4个图

% (a) 原始图像
subplot(2,2,1);
imshow(img);
title('Original Image');

% (b) 原始小波系数
subplot(2,2,2);
plot(C);
title('Wavelet Coefficients');
xlabel('Coefficient Index');
ylabel('Amplitude');
grid on;

% (c) 重建图像
subplot(2,2,3);
imshow(img_reconstructed);
title(sprintf('Reconstructed image'));

% (d) 稀疏小波系数 (保留前 S 个)
subplot(2,2,4);
plot(C_sparse);
title(sprintf('Sparse Wavelet Coefficients'));
xlabel('Coefficient Index');
ylabel('Amplitude');
grid on;
