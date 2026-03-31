# VitalSignsAI V2 — Xác suất, Thống kê & Toán học Machine Learning

## Hướng dẫn học tập toàn diện dành cho Học viên Cao học

> Tài liệu này giải thích **mọi khái niệm toán học** trong dự án VitalSignsAI
> từ nền tảng cơ bản nhất. Được viết cho học viên cao học ngành Xác suất & Thống kê
> muốn hiểu **TẠI SAO** mỗi công thức hoạt động, chứ không chỉ **NÓ LÀ GÌ**.

---

## Mục lục

1. [Phần A: Nền tảng Xác suất & Thống kê](#phần-a-nền-tảng-xác-suất--thống-kê)
2. [Phần B: Tại sao Hồi quy Tuyến tính hoạt động (Toán học)](#phần-b-tại-sao-hồi-quy-tuyến-tính-hoạt-động)
3. [Phần C: Hàm mất mát — Tại sao MSE là lựa chọn tốt nhất](#phần-c-hàm-mất-mát--tại-sao-mse-là-lựa-chọn-tốt-nhất)
4. [Phần D: Regularization — Toán học đằng sau Ridge, Lasso, ElasticNet](#phần-d-regularization--toán-học-đằng-sau-ridge-lasso-elasticnet)
5. [Phần E: Lựa chọn đặc trưng — Làm sao biết đặc trưng nào quan trọng](#phần-e-lựa-chọn-đặc-trưng)
6. [Phần F: Các chỉ số đánh giá — R² thực sự có nghĩa gì](#phần-f-các-chỉ-số-đánh-giá)
7. [Phần G: 80 Câu hỏi Phỏng vấn (Phong cách Người phỏng vấn)](#phần-g-80-câu-hỏi-phỏng-vấn)

---

# Phần A: Nền tảng Xác suất & Thống kê

## A.1 Biến ngẫu nhiên và Phân phối

Trong dự án của chúng ta, mỗi chỉ số sinh hiệu là một **biến ngẫu nhiên**. Khi đo nhịp tim của một bệnh nhân, chúng ta không nhận được một con số cố định — mà nhận được một giá trị được rút ra từ một phân phối xác suất.

### Tại sao Nhịp tim có Phân phối Chuẩn

Nếu bạn đo nhịp tim từ 3.000 bệnh nhân, các giá trị tập trung quanh một tâm (≈75 bpm) với hình dạng hình chuông. Điều này xảy ra nhờ **Định lý Giới hạn Trung tâm (CLT)**:

> Nhịp tim chịu ảnh hưởng bởi nhiều yếu tố nhỏ độc lập (tuổi, thể lực, stress, di truyền, thuốc, nhiệt độ...). Khi nhiều yếu tố độc lập cộng lại, tổng của chúng hội tụ về phân phối Chuẩn bất kể phân phối của từng yếu tố riêng lẻ.

$$
HR \sim \mathcal{N}(\mu, \sigma^2) \quad \text{trong đó } \mu \approx 75, \; \sigma \approx 12
$$

**Hàm mật độ xác suất (PDF) của phân phối Chuẩn:**

$$
f(x) = \frac{1}{\sigma\sqrt{2\pi}} \exp\left(-\frac{(x - \mu)^2}{2\sigma^2}\right)
$$

**Ý nghĩa từng phần:**
- $\mu$ = trung bình (tâm của hình chuông) = 75 bpm trong dữ liệu của chúng ta
- $\sigma$ = độ lệch chuẩn (độ rộng của hình chuông) = 12 bpm
- $\frac{1}{\sigma\sqrt{2\pi}}$ = hằng số chuẩn hóa (đảm bảo tổng diện tích = 1)
- $\exp\left(-\frac{(x-\mu)^2}{2\sigma^2}\right)$ = chính hình dạng chuông

**Tính chất quan trọng cho dự án:** ~68% bệnh nhân có HR nằm trong $[\mu - \sigma, \mu + \sigma]$ = [63, 87] bpm. Bệnh nhân ngoài $[\mu - 2\sigma, \mu + 2\sigma]$ = [51, 99] là bất thường và có thể đang xấu đi.

## A.2 Kỳ vọng (Trung bình)

**Kỳ vọng** $E[X]$ là trung bình lý thuyết — giá trị bạn sẽ nhận được nếu có thể đo vô hạn bệnh nhân:

$$
E[X] = \mu = \frac{1}{n} \sum_{i=1}^{n} x_i
$$

**Trong dự án:** $E[HR] = \bar{HR} = \frac{1}{3000}\sum_{i=1}^{3000} HR_i \approx 75.2$ bpm

Đây là trung bình mẫu $\bar{x}$, ước lượng trung bình tổng thể $\mu$.

## A.3 Phương sai và Độ lệch chuẩn

**Phương sai** đo mức độ phân tán của dữ liệu:

$$
\text{Var}(X) = \sigma^2 = \frac{1}{n-1} \sum_{i=1}^{n} (x_i - \bar{x})^2
$$

**Tại sao chia cho $n-1$ thay vì $n$?** Đây gọi là **hiệu chỉnh Bessel**. Khi tính $\bar{x}$ từ mẫu, chúng ta "sử dụng hết" một bậc tự do. Chia cho $n$ sẽ đánh giá thấp phương sai tổng thể thực một cách có hệ thống. Chia cho $n-1$ cho ta một **ước lượng không chệch**:

$$
E\left[\frac{1}{n-1}\sum(x_i - \bar{x})^2\right] = \sigma^2 \quad \text{(không chệch)}
$$

$$
E\left[\frac{1}{n}\sum(x_i - \bar{x})^2\right] = \frac{n-1}{n}\sigma^2 \quad \text{(chệch — quá nhỏ)}
$$

**Độ lệch chuẩn** là căn bậc hai của phương sai:

$$
\sigma = \sqrt{\text{Var}(X)}
$$

**Trong dự án:** $\sigma_{HR} \approx 12$ bpm nghĩa là hầu hết nhịp tim nằm trong khoảng ±12 bpm so với trung bình.

## A.4 Hiệp phương sai — Hai biến chuyển động cùng nhau như thế nào

**Hiệp phương sai** đo liệu hai biến tăng/giảm cùng nhau hay không:

$$
\text{Cov}(X, Y) = \frac{1}{n-1} \sum_{i=1}^{n} (x_i - \bar{x})(y_i - \bar{y})
$$

**Cách hiểu:**
- $\text{Cov} > 0$: Khi X tăng, Y có xu hướng tăng (vd: Tuổi và Huyết áp tâm thu)
- $\text{Cov} < 0$: Khi X tăng, Y có xu hướng giảm (vd: SpO₂ và Điểm rủi ro)
- $\text{Cov} = 0$: Không có mối quan hệ tuyến tính

**Vấn đề:** Hiệp phương sai phụ thuộc vào đơn vị đo của X và Y. Nếu đo huyết áp bằng mmHg hay kPa, ta nhận được hiệp phương sai khác nhau. Đây là lý do cần hệ số tương quan.

## A.5 Hệ số Tương quan Pearson

**Tương quan** là hiệp phương sai đã chuẩn hóa — luôn nằm giữa -1 và +1:

$$
r_{XY} = \frac{\text{Cov}(X, Y)}{\sigma_X \cdot \sigma_Y} = \frac{\sum_{i=1}^{n}(x_i - \bar{x})(y_i - \bar{y})}{\sqrt{\sum_{i=1}^{n}(x_i - \bar{x})^2} \cdot \sqrt{\sum_{i=1}^{n}(y_i - \bar{y})^2}}
$$

**Cách hiểu:**
- $r = +1$: Mối quan hệ tuyến tính dương hoàn hảo
- $r = -1$: Mối quan hệ tuyến tính âm hoàn hảo
- $r = 0$: Không có mối quan hệ tuyến tính (nhưng có thể có mối quan hệ phi tuyến!)
- $|r| > 0.7$: Tương quan mạnh
- $0.3 < |r| < 0.7$: Tương quan trung bình
- $|r| < 0.3$: Tương quan yếu

**Trong dự án:** Shock Index có $|r| = 0.46$ với Risk Score — cao nhất trong tất cả các đặc trưng. Đây là tương quan **trung bình**, thực tế là điển hình trong y tế (sinh học con người rất phức tạp và nhiễu).

**Lưu ý thống kê quan trọng:** Tương quan KHÔNG hàm ý nhân quả. Tương quan cao giữa Shock Index và Risk Score nghĩa là chúng biến đổi cùng nhau, nhưng không chứng minh rằng thay đổi Shock Index gây ra thay đổi rủi ro.

## A.6 Điểm Z (Điểm chuẩn hóa)

Điểm Z cho biết giá trị cách trung bình **bao nhiêu độ lệch chuẩn**:

$$
z = \frac{x - \mu}{\sigma}
$$

**Ví dụ:** Bệnh nhân có HR = 110 bpm, với $\mu = 75$, $\sigma = 12$:

$$
z = \frac{110 - 75}{12} = 2.92
$$

Nhịp tim của bệnh nhân này cao hơn trung bình 2.92 độ lệch chuẩn — nằm trong top ~0.2% của phân phối. Điều này đáng lo ngại về mặt lâm sàng.

**Tại sao chuẩn hóa trong dự án:** StandardScaler biến đổi mọi đặc trưng về $\mu = 0$ và $\sigma = 1$. Điều này có nghĩa:
1. Hệ số 0.496 cho Respiratory Rate nghĩa là "tăng 1 độ lệch chuẩn trong RR làm tăng rủi ro 0.496"
2. Có thể so sánh trực tiếp các hệ số giữa các đặc trưng (nếu không, hệ số cho HR tính bằng bpm và Temperature tính bằng °C sẽ không thể so sánh)

---

# Phần B: Tại sao Hồi quy Tuyến tính hoạt động

## B.1 Giả định Mô hình

Hồi quy Tuyến tính giả định biến mục tiêu $y$ là hàm tuyến tính của các đặc trưng $x$ cộng nhiễu ngẫu nhiên:

$$
y_i = \beta_0 + \beta_1 x_{i1} + \beta_2 x_{i2} + \cdots + \beta_p x_{ip} + \varepsilon_i
$$

Dạng ma trận:

$$
\mathbf{y} = \mathbf{X}\boldsymbol{\beta} + \boldsymbol{\varepsilon}
$$

trong đó:
- $\mathbf{y}$ là vector mục tiêu $n \times 1$ (3.000 điểm rủi ro)
- $\mathbf{X}$ là ma trận thiết kế $n \times (p+1)$ (3.000 bệnh nhân × 15 cột gồm hệ số chặn)
- $\boldsymbol{\beta}$ là vector hệ số $(p+1) \times 1$ (cái chúng ta muốn tìm)
- $\boldsymbol{\varepsilon}$ là vector sai số $n \times 1$ (nhiễu không thể giảm)

**Các giả định quan trọng:**
1. **Tuyến tính:** $E[y|X] = X\beta$ (mối quan hệ thực sự là tuyến tính)
2. **Độc lập:** Các $\varepsilon_i$ độc lập với nhau
3. **Phương sai đồng nhất (Homoscedasticity):** $\text{Var}(\varepsilon_i) = \sigma^2$ cho mọi $i$
4. **Chuẩn (Normality):** $\varepsilon_i \sim \mathcal{N}(0, \sigma^2)$ (sai số có phân phối chuẩn)

## B.2 Chứng minh Phương trình Chuẩn tắc (OLS)

**Mục tiêu:** Tìm $\boldsymbol{\beta}$ sao cho tổng bình phương phần dư (SSR) nhỏ nhất:

$$
L(\boldsymbol{\beta}) = \sum_{i=1}^{n}(y_i - \hat{y}_i)^2 = (\mathbf{y} - \mathbf{X}\boldsymbol{\beta})^T(\mathbf{y} - \mathbf{X}\boldsymbol{\beta})
$$

**Bước 1: Khai triển tích ma trận**

$$
L = \mathbf{y}^T\mathbf{y} - 2\boldsymbol{\beta}^T\mathbf{X}^T\mathbf{y} + \boldsymbol{\beta}^T\mathbf{X}^T\mathbf{X}\boldsymbol{\beta}
$$

**Bước 2: Tính gradient theo $\boldsymbol{\beta}$**

Sử dụng các quy tắc đạo hàm ma trận:
- $\frac{\partial}{\partial \boldsymbol{\beta}}(\boldsymbol{\beta}^T\mathbf{a}) = \mathbf{a}$
- $\frac{\partial}{\partial \boldsymbol{\beta}}(\boldsymbol{\beta}^T\mathbf{A}\boldsymbol{\beta}) = 2\mathbf{A}\boldsymbol{\beta}$ (khi $\mathbf{A}$ đối xứng)

$$
\frac{\partial L}{\partial \boldsymbol{\beta}} = -2\mathbf{X}^T\mathbf{y} + 2\mathbf{X}^T\mathbf{X}\boldsymbol{\beta}
$$

**Bước 3: Cho gradient bằng 0 và giải**

$$
-2\mathbf{X}^T\mathbf{y} + 2\mathbf{X}^T\mathbf{X}\boldsymbol{\beta} = \mathbf{0}
$$

$$
\mathbf{X}^T\mathbf{X}\boldsymbol{\beta} = \mathbf{X}^T\mathbf{y}
$$

$$
\boxed{\boldsymbol{\beta} = (\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T\mathbf{y}}
$$

Đây là **Phương trình Chuẩn tắc** — nghiệm dạng đóng của OLS (Bình phương Nhỏ nhất Thông thường).

**Tại sao đây là CỰC TIỂU chứ không phải cực đại?** Vì ma trận Hessian (đạo hàm bậc hai) là:

$$
\frac{\partial^2 L}{\partial \boldsymbol{\beta}^2} = 2\mathbf{X}^T\mathbf{X}
$$

$\mathbf{X}^T\mathbf{X}$ là **nửa xác định dương** (mọi trị riêng ≥ 0), nên điểm tới hạn thực sự là cực tiểu.

## B.3 Tại sao OLS là tốt nhất (Định lý Gauss-Markov)

**Định lý Gauss-Markov** phát biểu rằng trong tất cả **ước lượng tuyến tính không chệch**, OLS có **phương sai nhỏ nhất**. Nói cách khác, OLS là BLUE:

- **B**est (phương sai nhỏ nhất)
- **L**inear (hàm tuyến tính của y)
- **U**nbiased (không chệch: $E[\hat{\beta}] = \beta_{true}$)
- **E**stimator (ước lượng)

Điều này có nghĩa không phương pháp tuyến tính nào khác có thể đánh bại OLS về độ chính xác ước lượng (dưới các giả định). Ridge và Lasso cố ý tạo ra **chệch** để giảm phương sai (đánh đổi chệch-phương sai) — chúng hy sinh tính không chệch để dự đoán tốt hơn trên dữ liệu mới.

## B.4 Hồi quy Tuyến tính Đơn — Chứng minh Hệ số Góc

Với một đặc trưng $x$ và mục tiêu $y$, công thức hệ số góc có thể chứng minh trực tiếp:

$$
\beta_1 = \frac{\sum_{i=1}^{n}(x_i - \bar{x})(y_i - \bar{y})}{\sum_{i=1}^{n}(x_i - \bar{x})^2} = \frac{\text{Cov}(X,Y)}{\text{Var}(X)} = r_{XY} \cdot \frac{\sigma_Y}{\sigma_X}
$$

**Điều này cho thấy một mối quan hệ đẹp:** Hệ số góc bằng tương quan nhân với tỷ số độ lệch chuẩn. Nếu $X$ và $Y$ đều được chuẩn hóa (điểm z), thì $\sigma_X = \sigma_Y = 1$ và $\beta_1 = r_{XY}$.

**Trong dự án:** Cho Shock Index → Risk Score:
- $r = 0.46$, $\sigma_{Risk} \approx 1.31$, $\sigma_{SI} \approx 0.12$
- $\beta_1 = 0.46 \times \frac{1.31}{0.12} = 5.02$ (chưa chuẩn hóa)
- Sau chuẩn hóa: $\beta_1 = 0.46$ (bằng đúng hệ số tương quan)

---

# Phần C: Hàm mất mát — Tại sao MSE là lựa chọn tốt nhất

## C.1 Hàm mất mát là gì?

**Hàm mất mát** $L(\hat{y}, y)$ đo mức độ tệ của một dự đoán $\hat{y}$ so với giá trị thực $y$. Mục tiêu huấn luyện mô hình là cực tiểu hóa mất mát trung bình trên tất cả các mẫu.

## C.2 Sai số Bình phương Trung bình (MSE)

$$
\text{MSE} = \frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2
$$

### Tại sao MSE là lựa chọn mặc định — 5 Lý do Toán học

**Lý do 1: Liên hệ với Ước lượng Hợp lý Cực đại (MLE)**

Nếu sai số có phân phối chuẩn ($\varepsilon \sim \mathcal{N}(0, \sigma^2)$), thì cực tiểu hóa MSE tương đương với **cực đại hóa hàm hợp lý**:

$$
\mathcal{L}(\beta) = \prod_{i=1}^{n} \frac{1}{\sigma\sqrt{2\pi}} \exp\left(-\frac{(y_i - X_i\beta)^2}{2\sigma^2}\right)
$$

Lấy logarit:

$$
\log \mathcal{L} = -\frac{n}{2}\log(2\pi\sigma^2) - \frac{1}{2\sigma^2}\sum_{i=1}^{n}(y_i - X_i\beta)^2
$$

Cực đại hóa $\log \mathcal{L}$ tương đương với cực tiểu hóa $\sum(y_i - X_i\beta)^2$ = MSE × n.

**Điều này rất sâu sắc:** Nếu bạn tin rằng sai số có phân phối chuẩn (mà biểu đồ phần dư của chúng ta xác nhận), thì MSE là hàm mất mát **tối ưu về mặt thống kê**.

**Lý do 2: Khả vi mọi nơi**

$$
\frac{\partial}{\partial \hat{y}} (y - \hat{y})^2 = -2(y - \hat{y})
$$

Gradient này mượt và liên tục — gradient descent hoạt động hoàn hảo. MAE có điểm gián đoạn tại 0 ($|x|$ không khả vi tại $x=0$).

**Lý do 3: Tồn tại nghiệm dạng đóng**

MSE là hàm mất mát phổ biến duy nhất cho nghiệm dạng đóng (Phương trình Chuẩn tắc). Với MAE, bạn phải dùng tối ưu lặp.

**Lý do 4: Phạt sai số lớn nặng hơn**

Sai số 3.0 tốn $3^2 = 9$, trong khi sai số 1.0 tốn $1^2 = 1$. Điều này mong muốn trong y tế: bỏ sót bệnh nhân nguy kịch (sai số lớn) phải bị phạt nặng hơn nhiều so với đánh giá sai nhẹ bệnh nhân ổn định (sai số nhỏ).

**Lý do 5: Phân tích phương sai**

MSE phân tích thành chệch² + phương sai + nhiễu không thể giảm:

$$
E[\text{MSE}] = \text{Bias}^2(\hat{y}) + \text{Var}(\hat{y}) + \sigma^2_\varepsilon
$$

Đây là **đánh đổi chệch-phương sai** — nền tảng của mọi việc lựa chọn mô hình.

## C.3 Khi nào MSE KHÔNG phải là lựa chọn tốt nhất

| Tình huống | Hàm mất mát tốt hơn | Lý do |
|------------|---------------------|-------|
| Nhiều ngoại lai | MAE: $\frac{1}{n}\sum\|y_i - \hat{y}_i\|$ | MAE phạt ngoại lai tuyến tính, không bậc hai |
| Sai số không Chuẩn | Huber Loss | Kết hợp: MSE cho sai số nhỏ, MAE cho sai số lớn |
| Sai số tương đối quan trọng | MAPE | Coi sai số 10% như nhau ở mọi thang đo |
| Chi phí bất đối xứng | Quantile Loss | Phạt khác nhau cho dự đoán cao/thấp |

**Trong dự án:** Phân phối phần dư xấp xỉ chuẩn và có tâm tại 0 → MSE là phù hợp.

---

# Phần D: Regularization — Toán học đằng sau Ridge, Lasso, ElasticNet

## D.1 Tại sao cần Regularization?

**Vấn đề overfitting:** Với nhiều đặc trưng, OLS có thể tìm hệ số khớp hoàn hảo dữ liệu huấn luyện (bao gồm cả nhiễu) nhưng dự đoán rất tệ trên dữ liệu mới. Regularization thêm hình phạt cho hệ số lớn, buộc mô hình phải đơn giản hơn.

**Đánh đổi chệch-phương sai:**

$$
\text{Sai số kiểm tra kỳ vọng} = \underbrace{\text{Chệch}^2(\hat{y})}_{\text{quá đơn giản}} + \underbrace{\text{Var}(\hat{y})}_{\text{quá phức tạp}} + \underbrace{\sigma^2}_{\text{không thể giảm}}
$$

## D.2 Ridge Regression (L2) — Chứng minh đầy đủ

**Hàm mục tiêu:**

$$
L_{\text{Ridge}} = \underbrace{\sum_{i=1}^{n}(y_i - X_i\beta)^2}_{\text{khớp dữ liệu}} + \underbrace{\alpha \sum_{j=1}^{p}\beta_j^2}_{\text{giữ hệ số nhỏ}}
$$

**Chứng minh:**

$$
\frac{\partial L}{\partial \boldsymbol{\beta}} = -2\mathbf{X}^T\mathbf{y} + 2\mathbf{X}^T\mathbf{X}\boldsymbol{\beta} + 2\alpha\boldsymbol{\beta} = 0
$$

$$
\boxed{\boldsymbol{\beta}_{\text{Ridge}} = (\mathbf{X}^T\mathbf{X} + \alpha\mathbf{I})^{-1}\mathbf{X}^T\mathbf{y}}
$$

**Ý nghĩa hình học:** Ràng buộc L2 giới hạn $\beta$ trong một **hình cầu**. Vì hình cầu không có góc, hệ số bị co lại nhưng không bao giờ đạt chính xác bằng 0.

## D.3 Lasso Regression (L1) — Tại sao nó triệt tiêu đặc trưng

**Hàm mục tiêu:**

$$
L_{\text{Lasso}} = \sum_{i=1}^{n}(y_i - X_i\beta)^2 + \alpha \sum_{j=1}^{p}|\beta_j|
$$

**Nghiệm Coordinate Descent (ngưỡng mềm):**

$$
\beta_j \leftarrow \text{sign}(\tilde{\beta}_j) \cdot \max(|\tilde{\beta}_j| - \alpha, \; 0)
$$

**Tại sao triệt tiêu đặc trưng:** Nếu $|\tilde{\beta}_j| < \alpha$, thì $\max(|\tilde{\beta}_j| - \alpha, 0) = 0$ → hệ số trở thành chính xác bằng 0.

**Ý nghĩa hình học:** Ràng buộc L1 giới hạn $\beta$ trong một **hình thoi (diamond)**. Hình thoi có **góc nằm trên các trục tọa độ**. Điểm tối ưu thường nằm tại một góc, nơi một hoặc nhiều $\beta_j = 0$.

**Trong dự án:** Lasso đặt 3 trong 14 hệ số về 0 — Gender, Temperature thô, và một đặc trưng tổng hợp thừa.

## D.4 ElasticNet — Kết hợp cả hai

$$
L_{\text{ElasticNet}} = \sum_{i=1}^{n}(y_i - X_i\beta)^2 + \alpha_1 \sum_{j=1}^{p}|\beta_j| + \alpha_2 \sum_{j=1}^{p}\beta_j^2
$$

**Tại sao kết hợp?** Lasso có nhược điểm: khi các đặc trưng tương quan cao, nó chọn một và loại bỏ các đặc trưng còn lại một cách tùy tiện. Ridge giữ tất cả nhưng giảm hệ số. ElasticNet nhóm các đặc trưng tương quan — chọn theo nhóm (phần Lasso) đồng thời duy trì ổn định (phần Ridge).

---

# Phần E: Lựa chọn đặc trưng

## E.1 Phương pháp 1: Xếp hạng Tương quan Pearson

| Hạng | Đặc trưng | $|r|$ | Giải thích |
|------|-----------|-------|------------|
| 1 | Shock_Index | 0.461 | Dự đoán đơn biến tốt nhất — nắm bắt tương tác HR+BP |
| 2 | SpO2_Deficit | 0.421 | Thiếu oxy là tín hiệu rủi ro mạnh |
| 3 | Respiratory_Rate | 0.383 | Thở nhanh = phản ứng stress |
| 4 | Systolic_BP | 0.352 | BP thấp = tưới máu kém |
| 5 | Rate_Pressure_Product | 0.298 | Chỉ số gánh nặng tim |
| 6 | Age | 0.274 | Bệnh nhân lớn tuổi dễ tổn thương hơn |
| ... | Gender | 0.013 | Gần như không tương quan → Lasso loại bỏ |

## E.2 Phương pháp 2: Lựa chọn tự động bằng Lasso

Lasso cung cấp lựa chọn đặc trưng **có cơ sở toán học** — dùng dữ liệu để quyết định giữ đặc trưng nào. Đây là phương pháp nghiêm ngặt hơn lựa chọn thủ công.

**Tại sao Lasso loại bỏ Gender ($\beta = 0$):** Gender có tương quan gần bằng 0 với Risk Score ($|r| = 0.013$). Ngay cả khi có mặt các đặc trưng khác, Gender không thêm thông tin dự đoán nào.

## E.3 Phương pháp 3: Độ lớn Hệ số (Sau chuẩn hóa)

| Đặc trưng | Hệ số LR Đa biến | Ý nghĩa |
|-----------|-------------------|---------|
| Respiratory_Rate | **+0.496** | Dự đoán dương mạnh nhất. Tăng 1σ → +0.496 rủi ro |
| Rate_Pressure_Product | **+0.438** | Gánh nặng tim cao → rủi ro cao |
| Pulse_Pressure | **−0.364** | Hiệu áp rộng → rủi ro thấp hơn (tim khỏe) |
| Systolic_BP | **−0.292** | BP cao hơn → rủi ro thấp hơn (tưới máu đủ) |
| Shock_Index | **+0.279** | SI cao → bất ổn huyết động |
| Gender | **−0.013** | Gần bằng 0 → không quan trọng |

---

# Phần F: Các chỉ số đánh giá

## F.1 R² từ góc độ Xác suất

$$
R^2 = 1 - \frac{SS_{res}}{SS_{tot}} = 1 - \frac{\sum(y_i - \hat{y}_i)^2}{\sum(y_i - \bar{y})^2}
$$

**Phân tích:**

$$
\underbrace{\sum(y_i - \bar{y})^2}_{SS_{tot}} = \underbrace{\sum(\hat{y}_i - \bar{y})^2}_{SS_{reg}} + \underbrace{\sum(y_i - \hat{y}_i)^2}_{SS_{res}}
$$

$$
\text{Phương sai tổng} = \text{Phương sai giải thích được} + \text{Phương sai không giải thích được}
$$

**R² = 0.5715 của chúng ta có nghĩa:** 57.15% biến thiên trong Risk Score được giải thích bởi 14 đặc trưng sinh hiệu. 42.85% còn lại do các yếu tố chưa đo (thuốc, bệnh đi kèm, xét nghiệm, di truyền...).

## F.2 Tại sao cần Adjusted R²

R² có nhược điểm toán học — nó **không bao giờ giảm** khi thêm đặc trưng, kể cả đặc trưng nhiễu ngẫu nhiên. Adjusted R² khắc phục:

$$
R^2_{adj} = 1 - (1 - R^2) \cdot \frac{n-1}{n-p-1}
$$

**Trong dự án:**
- Multiple LR (14 đặc trưng): $R^2 = 0.5715$, $R^2_{adj} = 0.5613$ (chênh lệch = 0.010)
- Polynomial (119 đặc trưng): $R^2 = 0.5731$, $R^2_{adj} = 0.4673$ (chênh lệch = **0.106!**)

Chênh lệch lớn ở Polynomial xác nhận 119 đặc trưng phần lớn là nhiễu.

---

# Phần G: 80 Câu hỏi Phỏng vấn

## Mục 1: Xác suất & Thống kê (Q1–Q15)

### Q1: Định lý Giới hạn Trung tâm (CLT) là gì, và tại sao nó quan trọng cho dự án?

CLT phát biểu rằng phân phối mẫu của trung bình của bất kỳ biến ngẫu nhiên độc lập nào tiệm cận phân phối Chuẩn khi cỡ mẫu tăng, bất kể phân phối gốc. Trong dự án, điều này quan trọng vì: (1) Nó biện minh cho việc sử dụng giả định phân phối Chuẩn cho sinh hiệu. (2) Nó đảm bảo ước lượng OLS hội tụ về hệ số thực khi thu thập thêm dữ liệu. (3) Nó xác nhận việc sử dụng MSE là hàm mất mát (vì MSE tối ưu dưới giả định chuẩn).

### Q2: Sự khác biệt giữa tham số tổng thể và thống kê mẫu là gì?

Tham số tổng thể (vd: $\mu$, $\sigma$) mô tả toàn bộ quần thể, cố định nhưng không biết. Thống kê mẫu (vd: $\bar{x}$, $s$) được tính từ dữ liệu và là ước lượng của tham số. Với 3.000 bệnh nhân, $\bar{HR} = 75.2$ là thống kê mẫu ước lượng trung bình tổng thể thực $\mu_{HR}$.

### Q3: Tại sao chia cho $n-1$ khi tính phương sai mẫu?

Hiệu chỉnh Bessel. Trung bình mẫu $\bar{x}$ được tính từ cùng dữ liệu, tiêu thụ một bậc tự do. Không hiệu chỉnh, chúng ta đánh giá thấp phương sai một cách có hệ thống.

### Q4: Hai đặc trưng "đa cộng tuyến" nghĩa là gì?

Đa cộng tuyến (multicollinearity) nghĩa là hai hoặc nhiều đặc trưng có tương quan tuyến tính cao. Trong dự án, Systolic_BP và MAP có $r > 0.9$ vì MAP được tính từ SBP. Điều này khiến ma trận $X^TX$ gần suy biến, làm hệ số OLS không ổn định. Ridge sửa lỗi này bằng cách thêm $\alpha I$.

### Q5: Làm sao kiểm tra một hệ số có ý nghĩa thống kê?

Dùng kiểm định t. Cho hệ số $\beta_j$, tính $t = \frac{\hat{\beta}_j}{SE(\hat{\beta}_j)}$. Dưới giả thuyết $H_0: \beta_j = 0$, nó tuân theo phân phối t với $n - p - 1$ bậc tự do. Nếu $|t| > t_{critical}$ (hay p-value < 0.05), ta bác bỏ $H_0$ và kết luận đặc trưng có ý nghĩa thống kê.

### Q6: P-value trong ngữ cảnh hồi quy là gì?

P-value cho hệ số $\beta_j$ là xác suất quan sát được hệ số cực đoan bằng $\hat{\beta}_j$ nếu hệ số thực bằng 0. P-value = 0.03 nghĩa là có 3% khả năng thấy kết quả này do ngẫu nhiên. P-value < 0.05 theo quy ước được coi là "có ý nghĩa thống kê."

### Q7: Phương sai không đồng nhất (heteroscedasticity) là gì và phát hiện thế nào?

Phương sai không đồng nhất nghĩa là phương sai phần dư thay đổi — nó thay đổi theo giá trị dự đoán. Phát hiện bằng biểu đồ Phần dư vs Giá trị Dự đoán (Biểu đồ 10). Nếu điểm rải tạo hình phễu → có phương sai không đồng nhất. Biểu đồ của chúng ta cho thấy phân tán đều, xác nhận phương sai đồng nhất.

### Q8: Bậc tự do trong hồi quy là gì?

Tổng bậc tự do = $n - 1$. Hồi quy sử dụng $p$ bậc tự do. Bậc tự do phần dư = $n - p - 1$. Với 600 mẫu kiểm tra và 14 đặc trưng: df phần dư = 600 - 14 - 1 = 585.

### Q9: Kiểm định F trong hồi quy là gì?

Kiểm định F đánh giá liệu mô hình tổng thể có ý nghĩa thống kê. $F = \frac{SS_{reg}/p}{SS_{res}/(n-p-1)}$. F-statistic lớn (p-value nhỏ) nghĩa là mô hình giải thích phương sai nhiều hơn đáng kể so với mô hình không có đặc trưng.

### Q10: Giải thích sai lầm Loại I và Loại II trong bối cảnh rủi ro bệnh nhân.

Sai lầm Loại I (dương tính giả): Mô hình cảnh báo bệnh nhân nguy hiểm nhưng thực tế ổn định. Chi phí: chú ý không cần thiết, mệt mỏi cảnh báo. Sai lầm Loại II (âm tính giả): Mô hình nói "rủi ro thấp" nhưng bệnh nhân thực sự đang xấu đi. Chi phí: can thiệp trễ có thể tử vong. Trong y tế, Loại II nguy hiểm hơn nhiều.

### Q11: Luật Số Lớn là gì và áp dụng thế nào?

Luật Số Lớn phát biểu rằng khi cỡ mẫu tăng, trung bình mẫu hội tụ về trung bình tổng thể. Với 3.000 bệnh nhân, các thống kê mẫu là ước lượng đáng tin cậy. Nếu chỉ có 30 bệnh nhân, mô hình sẽ không đáng tin do biến động lấy mẫu cao.

### Q12: Khoảng tin cậy cho hệ số hồi quy là gì?

KTC 95% cho $\beta_j$ là $\hat{\beta}_j \pm t_{0.025, n-p-1} \cdot SE(\hat{\beta}_j)$. Nếu KTC chứa 0, hệ số không có ý nghĩa thống kê ở mức 5%.

### Q13: Tại sao phần dư phải có phân phối chuẩn?

Nếu phần dư chuẩn thì: (1) OLS là ước lượng hợp lý cực đại. (2) Kiểm định t và F cho hệ số là chính xác. (3) Khoảng dự đoán chính xác. Kiểm tra bằng histogram phần dư — phải có dạng hình chuông, tâm tại 0.

### Q14: Sự khác biệt giữa tương quan và hồi quy?

Tương quan đo cường độ và hướng liên hệ tuyến tính (đối xứng: $r_{XY} = r_{YX}$). Hồi quy ước lượng hàm toán học ánh xạ X sang Y (bất đối xứng). Tương quan mang tính mô tả; hồi quy mang tính dự đoán.

### Q15: Sai số chuẩn của hồi quy (SER) là gì?

$SER = \sqrt{\frac{SS_{res}}{n - p - 1}}$. Nó ước lượng độ lệch chuẩn của sai số $\varepsilon$. Trong dự án, SER ≈ 0.86, nghĩa là dự đoán thường lệch khoảng 0.86 điểm rủi ro.

---

## Mục 2: Lý thuyết Hồi quy Tuyến tính (Q16–Q30)

### Q16: Tại sao gọi là "Bình phương Nhỏ nhất Thông thường" (Ordinary Least Squares)?

"Thông thường" (Ordinary) để phân biệt với Bình phương Nhỏ nhất Tổng quát (GLS) và Bình phương Nhỏ nhất có Trọng số (WLS). OLS giả định trọng số bằng nhau cho mọi quan sát và phương sai sai số không đổi.

### Q17: Chứng minh công thức hệ số góc của Simple LR?

Cực tiểu hóa $L = \sum(y_i - \beta_0 - \beta_1 x_i)^2$. Lấy $\frac{\partial L}{\partial \beta_1} = -2\sum x_i(y_i - \beta_0 - \beta_1 x_i) = 0$. Thay $\beta_0 = \bar{y} - \beta_1\bar{x}$ và giải ra $\beta_1 = \frac{\sum(x_i-\bar{x})(y_i-\bar{y})}{\sum(x_i-\bar{x})^2}$.

### Q18: Điều gì xảy ra nếu $X^TX$ suy biến (không khả nghịch)?

Nếu các đặc trưng cộng tuyến hoàn hảo (vd: $x_3 = 2x_1 + x_2$), $X^TX$ có định thức bằng 0 và không thể nghịch đảo. OLS có vô số nghiệm. Ridge sửa điều này vì $(X^TX + \alpha I)$ luôn khả nghịch khi $\alpha > 0$.

### Q19: Ý nghĩa hình học của bình phương nhỏ nhất?

Giá trị dự đoán $\hat{y} = X\beta$ nằm trong không gian cột của $X$. OLS tìm điểm trong không gian con này gần $y$ nhất — đây là **phép chiếu trực giao** của $y$ lên không gian cột. Phần dư $y - \hat{y}$ vuông góc với không gian cột.

### Q20: Tại sao Polynomial Regression gần như không cải thiện Multiple LR?

$R^2$ chỉ tăng từ 0.5715 lên 0.5731 (+0.0016). Điều này nghĩa là mối quan hệ sinh hiệu → rủi ro xấp xỉ tuyến tính. Adjusted $R^2$ thực tế giảm từ 0.5613 xuống 0.4673 — xác nhận 105 đặc trưng thêm phần lớn là nhiễu.

### Q21: Số điều kiện (condition number) là gì và tại sao quan trọng?

Số điều kiện của $X^TX$: $\kappa = \frac{\lambda_{max}}{\lambda_{min}}$ trong đó $\lambda$ là trị riêng. Số điều kiện cao ($>30$) cho thấy đa cộng tuyến. Ridge giảm số điều kiện bằng cách tăng tất cả trị riêng thêm $\alpha$.

### Q22: Giải thích đánh đổi chệch-phương sai qua 6 mô hình của chúng ta.

Simple LR: chệch cao (quá đơn giản), phương sai thấp → underfit. Multiple LR: chệch vừa, phương sai vừa → cân bằng tốt. Polynomial: chệch thấp, phương sai cao → overfit (Adj R² giảm). Ridge: chệch cao hơn MLR một chút, phương sai thấp hơn. Lasso: chệch vừa (loại bỏ đặc trưng), phương sai thấp → tiết kiệm. ElasticNet: cân bằng giữa Lasso và Ridge.

### Q23: Những giả định nào của LR có thể bị vi phạm trong y tế?

(1) Tuyến tính — sinh hiệu có thể có hiệu ứng ngưỡng (HR=100 bình thường, HR=140 cấp cứu). (2) Độc lập — đo lường lặp lại trên cùng bệnh nhân có tương quan. (3) Chuẩn — điểm rủi ro có thể lệch phải (đa số bệnh nhân rủi ro thấp). (4) Phương sai đồng nhất — sai số mô hình có thể lớn hơn cho bệnh nhân rủi ro cao.

### Q24: Ma trận hat là gì và nó cho biết điều gì?

$H = X(X^TX)^{-1}X^T$. Giá trị dự đoán là $\hat{y} = Hy$. Phần tử đường chéo $h_{ii}$ đo đòn bẩy (leverage) của mỗi quan sát — mức ảnh hưởng của điểm $i$ lên dự đoán của chính nó.

### Q25: Khoảng cách Cook là gì?

Khoảng cách Cook đo mức thay đổi của tất cả giá trị dự đoán khi loại bỏ quan sát $i$. $D_i = \frac{(\hat{y} - \hat{y}_{(i)})^T(\hat{y} - \hat{y}_{(i)})}{p \cdot MSE}$. Điểm có $D_i > 1$ có ảnh hưởng rất lớn.

### Q26: Ridge chọn đặc trưng nào để co lại nhiều nhất?

Ridge co đặc trưng tỷ lệ với đóng góp trị riêng. Đặc trưng theo hướng trị riêng nhỏ của $X^TX$ (đa cộng tuyến cao) bị co nhiều nhất. Đặc trưng theo hướng trị riêng lớn (hướng độc lập) bị co ít nhất.

### Q27: Lasso có thể chọn nhiều đặc trưng hơn số mẫu ($p > n$) không?

Không. Lasso chọn tối đa $n$ đặc trưng khi $p > n$. Đây là hạn chế. ElasticNet khắc phục — phần L2 cho phép nhóm đặc trưng tương quan ngay cả khi $p > n$.

### Q28: Thuật toán LARS cho Lasso là gì?

Least Angle Regression (LARS) là thuật toán hiệu quả tính toàn bộ đường nghiệm Lasso (mọi giá trị $\alpha$) trong một lần. Nó bắt đầu với mọi hệ số bằng 0 và tăng từng cái một, luôn theo hướng tương quan nhất với phần dư hiện tại.

### Q29: Làm sao chọn $\alpha$ tốt nhất cho Ridge/Lasso?

Dùng cross-validation. Thử nhiều giá trị $\alpha$ (vd: $10^{-4}$ đến $10^{4}$), tính R² CV 5-fold cho mỗi giá trị, chọn $\alpha$ có CV score cao nhất. `RidgeCV` và `LassoCV` trong scikit-learn làm tự động.

### Q30: Sự khác biệt L1 và L2 norm về hình học?

Chuẩn L2 ($\|\beta\|_2 = \sqrt{\sum\beta_j^2}$) định nghĩa hình cầu — mượt, không góc. Chuẩn L1 ($\|\beta\|_1 = \sum|\beta_j|$) định nghĩa hình thoi — góc trên trục tọa độ. Đường đồng mức MSE (hình elip) chạm hình thoi tại góc (nghiệm thưa) nhưng chạm hình cầu tại điểm mượt (nghiệm dày).

---

## Mục 3: Hàm mất mát & Tối ưu hóa (Q31–Q45)

### Q31: Chứng minh MSE tương đương MLE dưới sai số Gauss.

Cho $y_i = X_i\beta + \varepsilon_i$ với $\varepsilon_i \sim N(0, \sigma^2)$. Hàm hợp lý: $L = \prod \frac{1}{\sigma\sqrt{2\pi}}\exp(-\frac{(y_i-X_i\beta)^2}{2\sigma^2})$. Log-likelihood: $\ell = -\frac{n}{2}\log(2\pi\sigma^2) - \frac{1}{2\sigma^2}\sum(y_i-X_i\beta)^2$. Cực đại hóa $\ell$ theo $\beta$ tương đương cực tiểu hóa $\sum(y_i-X_i\beta)^2 = n \times MSE$.

### Q32: Khi nào dùng MAE thay vì MSE?

Khi có ngoại lai và bạn không muốn chúng chi phối mô hình. MAE coi sai số 10 tệ gấp 10× sai số 1 (tuyến tính). MSE coi tệ gấp 100× (bậc hai). Trong y tế có giá trị cực đoan (lỗi mã hóa, trục trặc thiết bị), MAE vững hơn.

### Q33: Hàm Huber loss là gì và khi nào dùng?

$$
L_\delta(e) = \begin{cases} \frac{1}{2}e^2 & \text{nếu } |e| \leq \delta \\ \delta|e| - \frac{1}{2}\delta^2 & \text{nếu } |e| > \delta \end{cases}
$$

Huber loss hoạt động như MSE cho sai số nhỏ và MAE cho sai số lớn. Dùng khi muốn hiệu quả thống kê của MSE nhưng vững chắc của MAE.

### Q34: Tại sao MAPE có vấn đề trong dự án?

MAPE = $\frac{1}{n}\sum\frac{|y_i - \hat{y}_i|}{|y_i|}$. Khi $y_i$ gần 0 (bệnh nhân rủi ro thấp với Risk Score ≈ 0.1), sai số tuyệt đối nhỏ (0.5) tạo sai số phần trăm 500%. Điều này làm MAPE lớn vô nghĩa.

### Q35: Gradient descent là gì và tại sao OLS không cần?

Gradient descent lặp cập nhật $\beta \leftarrow \beta - \eta \nabla L$, bước theo hướng giảm mất mát. OLS không cần vì có **nghiệm dạng đóng** (Phương trình Chuẩn tắc). Tuy nhiên, Lasso và ElasticNet dùng coordinate descent vì hình phạt L1 không cho nghiệm dạng đóng.

### Q36: Batch và stochastic gradient descent khác nhau thế nào?

Batch GD tính gradient dùng toàn bộ $n$ mẫu — chính xác nhưng chậm. Stochastic GD dùng một mẫu ngẫu nhiên — nhiễu nhưng nhanh. Mini-batch GD dùng tập con ngẫu nhiên. Cho Linear Regression với Normal Equation, không cần phương pháp nào trong số này.

### Q37: MSE thay đổi thế nào khi độ phức tạp mô hình tăng?

MSE huấn luyện luôn giảm (hoặc giữ nguyên) khi thêm đặc trưng. MSE kiểm tra ban đầu giảm (mô hình cải thiện) rồi tăng (overfitting). Độ phức tạp tối ưu là nơi MSE kiểm tra nhỏ nhất.

### Q38: Cross-validation và sai số kiểm tra liên quan thế nào?

Cross-validation ước lượng sai số kiểm tra kỳ vọng bằng cách trung bình qua K fold giữ lại. Đáng tin cậy hơn một lần chia train/test duy nhất. R² CV 5-fold ≈ 0.57 rất gần R² test = 0.5715, xác nhận hiệu suất ổn định.

### Q39: Training loss và validation loss khác nhau thế nào?

Training loss đo mô hình khớp dữ liệu huấn luyện tốt thế nào. Validation loss đo khả năng tổng quát hóa. Chênh lệch lớn (training << validation) cho thấy overfitting. Trong learning curve của chúng ta, cả hai hội tụ → không overfitting.

### Q40: Tại sao R² không phải là chỉ số duy nhất cần báo cáo?

R² không cho biết độ lớn sai số (mô hình R²=0.9 vẫn có thể có sai số tuyệt đối lớn). Chúng ta cũng báo cáo MAE (độ lớn sai số trung bình), RMSE (sai số theo đơn vị mục tiêu), và Adjusted R² (phạt cho độ phức tạp).

---

## Mục 4: Kỹ thuật Đặc trưng & Lựa chọn (Q41–Q55)

### Q41: Tại sao Shock Index dự đoán tốt hơn Heart Rate đơn lẻ?

Heart Rate đơn lẻ mơ hồ: HR=95 có thể là người trẻ khỏe mạnh sau khi đi bộ (bình thường) hoặc bệnh nhân cao tuổi chảy máu trong (nguy hiểm). Shock Index = HR/SBP giải quyết: HR=95, SBP=120 → SI=0.79 (bình thường) so với HR=95, SBP=75 → SI=1.27 (sốc). Chia cho SBP đặt nhịp tim vào bối cảnh.

### Q42: Tại sao dùng $|Temp - 36.6|$ thay vì Temperature thô?

Temperature thô có quan hệ hình U với rủi ro: cả sốt (38.5°C) và hạ nhiệt (35.0°C) đều nguy hiểm. Tương quan Pearson với hình U gần bằng 0. Giá trị tuyệt đối biến hình U thành quan hệ tăng đơn điệu.

### Q43: Lời nguyền chiều (curse of dimensionality) là gì?

Khi số đặc trưng tăng, thể tích không gian đặc trưng tăng theo cấp số nhân. Dữ liệu trở nên thưa. Với 119 đặc trưng polynomial và chỉ 2.400 mẫu huấn luyện, chúng ta có ~20 mẫu/đặc trưng — ranh giới cho hồi quy đáng tin cậy.

### Q44: Tương tác đặc trưng là gì, và tại sao $HR \times SBP$ hữu ích?

Tương tác nghĩa là ảnh hưởng của một đặc trưng phụ thuộc vào giá trị đặc trưng khác. $HR \times SBP$ nắm bắt Rate-Pressure Product (gánh nặng tim). Bệnh nhân có CẢ HR cao VÀ SBP cao chịu stress tim lớn hơn nhiều so với từng yếu tố riêng lẻ.

### Q45: StandardScaler ảnh hưởng đến diễn giải đặc trưng quan trọng thế nào?

Trước khi chuẩn hóa, độ lớn hệ số phụ thuộc đơn vị đặc trưng. Sau chuẩn hóa (z-score), cả hai đặc trưng có σ=1, nên hệ số 0.5 nghĩa là "thay đổi 1 độ lệch chuẩn thay đổi rủi ro 0.5." Hệ số có thể so sánh trực tiếp.

### Q46: VIF là gì và phát hiện đa cộng tuyến thế nào?

Variance Inflation Factor: $VIF_j = \frac{1}{1 - R^2_j}$ trong đó $R^2_j$ là R² từ hồi quy đặc trưng $j$ lên tất cả đặc trưng khác. VIF > 5 cho thấy đa cộng tuyến trung bình; VIF > 10 nghiêm trọng.

### Q47: Tại sao không loại bỏ thủ công tất cả đặc trưng tương quan?

Vì: (1) Có thể loại nhầm — đặc trưng giữ lại có thể kém dự đoán hơn cái bị loại. (2) Mất thông tin — ngay cả đặc trưng tương quan cũng mang tín hiệu hơi khác. (3) Lasso làm tự động và tối ưu.

### Q48: Thêm đặc trưng thời gian thế nào nếu có dữ liệu chuỗi thời gian?

Tính thống kê trượt: $\text{HR\_mean\_12h}$, $\text{HR\_slope}$, $\text{HR\_std\_12h}$, $\text{HR\_delta} = HR_t - HR_{t-1}$. Chúng nắm bắt xu hướng mà đo lường đơn điểm bỏ sót. Nhịp tim tăng dần (slope dương) đáng lo ngại hơn ổn định.

### Q49: One-hot encoding là gì và khi nào cần?

One-hot encoding chuyển biến phân loại thành cột nhị phân: Gender="Male" → [1,0]. Trong dữ liệu chúng ta, Gender đã là nhị phân (0/1), không cần encoding.

### Q50: Bẫy biến giả (dummy variable trap) là gì?

Nếu biến phân loại có $k$ nhóm và tạo $k$ cột nhị phân, chúng tổng bằng 1 cho mọi hàng — tạo đa cộng tuyến hoàn hảo. Giải pháp: bỏ một nhóm (nhóm tham chiếu) và dùng $k-1$ cột.

---

## Mục 5: Đánh giá & Chẩn đoán Mô hình (Q51–Q65)

### Q51: Diễn giải biểu đồ phần dư thế nào?

Phân tán ngẫu nhiên quanh 0 → giả định đúng. Hình phễu → phương sai không đồng nhất. Hình cong → phi tuyến. Biểu đồ chúng ta cho thấy phân tán ngẫu nhiên → giả định tuyến tính hợp lý.

### Q52: Learning curve cho biết gì về chệch vs phương sai?

Cả hai đường thấp → chệch cao (underfit). Training cao nhưng CV thấp → phương sai cao (overfit). Cả hai hội tụ ở mức vừa → cân bằng tốt. Đường của chúng ta hội tụ tại R²≈0.57 → mô hình đã đạt năng lực với đặc trưng tuyến tính.

### Q53: Chọn giữa R², MAE, và RMSE để báo cáo thế nào?

Báo cáo cả ba. R² truyền đạt "tỷ lệ giải thích" (cho nhà thống kê). MAE truyền đạt "độ lớn sai số trung bình" (cho bác sĩ). RMSE truyền đạt "sai số điển hình" nhưng phạt sai số lớn nhiều hơn (cho quản lý bệnh viện).

### Q54: QQ-plot là gì và giúp đánh giá chuẩn phần dư thế nào?

QQ-plot vẽ phân vị phần dư so với phân vị lý thuyết Chuẩn. Nếu phần dư thực sự chuẩn, các điểm nằm trên đường thẳng. Lệch hình S → đuôi nặng; hình chuối → lệch.

### Q55: Nếu R² = 0.57, mô hình có "tệ" không?

Không. R² phải được hiểu trong ngữ cảnh. Trong vật lý (thí nghiệm kiểm soát), R² < 0.9 có thể tệ. Trong y tế (dữ liệu sinh học nhiễu), R² = 0.57 chỉ với sinh hiệu (không xét nghiệm, không tiền sử) là có ý nghĩa. Các mô hình chỉ dùng sinh hiệu công bố đạt R² = 0.3–0.6.

### Q56: Overfitting là gì và phát hiện thế nào?

Overfitting = mô hình học nhiễu trong dữ liệu huấn luyện, thất bại trên dữ liệu mới. Phát hiện: chênh lệch lớn giữa hiệu suất huấn luyện và kiểm tra. Polynomial có Adj R² = 0.47 (chênh lớn từ R² = 0.57) → overfit nhẹ. Multiple LR chênh nhỏ → không overfit.

### Q57: Cross-validation là gì và tại sao 5-fold là chuẩn?

K-fold CV chia dữ liệu thành K phần bằng nhau. Huấn luyện trên K-1 phần, đánh giá trên phần giữ lại. Lặp K lần. Trung bình K điểm. 5-fold chuẩn vì: mỗi fold kiểm tra có 20% dữ liệu, huấn luyện dùng 80%, 5 lần lặp tính toán hợp lý.

### Q58: Tập validation và tập test khác nhau thế nào?

Tập validation dùng trong phát triển để tinh chỉnh siêu tham số. Tập test CHỈ dùng cuối cùng để đánh giá — không bao giờ dùng khi huấn luyện hoặc tinh chỉnh. Dùng tập test cho quyết định là "rò rỉ dữ liệu."

### Q59: Làm sao kiểm định thống kê để so sánh hai mô hình?

Dùng kiểm định t ghép cặp trên điểm cross-validation. Cho mỗi fold $k$, tính $d_k = R^2_{A,k} - R^2_{B,k}$. Kiểm định $H_0: \mu_d = 0$. Nếu p-value < 0.05, sự khác biệt có ý nghĩa thống kê.

### Q60: Khoảng dự đoán vs khoảng tin cậy cho bệnh nhân mới?

Khoảng tin cậy cho $E[\hat{y}|x]$: ước lượng sự không chắc chắn của dự đoán **trung bình** tại $x$. Khoảng dự đoán cho $y_i$ cụ thể: ước lượng điểm rủi ro thực của **bệnh nhân cá nhân**. Khoảng dự đoán luôn rộng hơn vì bao gồm cả sự không chắc chắn ước lượng và biến thiên cá nhân ($\sigma^2$).

---

## Mục 6: Ứng dụng Lâm sàng & Triển khai (Q61–Q70)

### Q61: Bác sĩ hỏi: "Tại sao tôi nên tin phương trình của bạn?" Bạn trả lời sao?

"Phương trình được rút ra từ 3.000 hồ sơ bệnh nhân bằng phương pháp đã được chứng minh toán học (OLS) — tiêu chuẩn thống kê hơn 200 năm. Mỗi hệ số có diễn giải lâm sàng rõ ràng — ví dụ, tăng 1 độ lệch chuẩn Respiratory Rate làm tăng điểm rủi ro 0.496. Mô hình giải thích 57% biến thiên rủi ro chỉ với sinh hiệu thường quy. Nó không phải hộp đen — bạn có thể thấy chính xác mỗi sinh hiệu đóng góp thế nào."

### Q62: Y tá hỏi: "Risk Score bao nhiêu cần cảnh báo?" Bạn khuyến nghị gì?

Dùng phân phối dự đoán: phân vị 75% ≈ 4.5, phân vị 90% ≈ 5.8. Khuyến nghị: Xanh (0–3, ổn định), Vàng (3–5, theo dõi), Cam (5–7, đánh giá sớm), Đỏ (7+, đánh giá ngay).

### Q63: Nếu phân phối dữ liệu bệnh viện khác dữ liệu huấn luyện?

Đây gọi là "dataset shift." Mô hình cần được huấn luyện lại trên dữ liệu địa phương. Thu thập 500+ bệnh nhân từ bệnh viện mục tiêu, chạy lại pipeline, so sánh hiệu suất.

### Q64: Giải thích R² = 0.57 cho giám đốc bệnh viện kỳ vọng 95%?

"R² = 0.57 nghĩa là sinh hiệu giải thích 57% rủi ro — 43% còn lại từ yếu tố chưa đo: thuốc, xét nghiệm, tiền sử bệnh, ngẫu nhiên sinh học. Thêm xét nghiệm máu (hemoglobin, lactate) có thể đẩy R² lên trên 0.75 — đây là bước tiếp theo rõ ràng."

### Q65: Cỡ mẫu tối thiểu cần thiết cho Linear Regression?

Quy tắc: ít nhất 10–20 quan sát/đặc trưng. Với 14 đặc trưng, cần 140–280 tối thiểu. Chúng ta có 2.400 (171/đặc trưng) — vượt ngưỡng.

---

## Mục 7: Câu hỏi Nâng cao & Hóc búa (Q66–Q80)

### Q66: R² có thể âm không?

Có. Nếu mô hình tệ hơn dự đoán trung bình cho mọi bệnh nhân, $SS_{res} > SS_{tot}$, và $R^2 < 0$.

### Q67: OLS là trường hợp đặc biệt của MLE?

Đúng — OLS bằng MLE khi sai số có phân phối chuẩn với phương sai không đổi. Đây là liên hệ Gauss-Markov.

### Q68: Đường regularization path là gì?

Đường regularization path vẽ giá trị hệ số khi $\alpha$ thay đổi từ 0 đến ∞. Tại $\alpha = 0$: hệ số OLS. Khi $\alpha$ tăng: Ridge co tất cả về 0; Lasso loại đặc trưng từng cái. Đường cho thấy đặc trưng nào "mạnh nhất" (bị loại cuối cùng).

### Q69: Có thể dùng Linear Regression cho phân loại (xấu đi có/không)?

Về mặt kỹ thuật có, nhưng không tối ưu. Linear Regression dự đoán giá trị liên tục (có thể ngoài [0,1]). Logistic Regression là tương đương đúng — áp dụng hàm sigmoid: $P(y=1) = \frac{1}{1+e^{-X\beta}}$.

### Q70: Mối liên hệ giữa Ridge và hồi quy Bayesian?

Ridge Regression tương đương Hồi quy Tuyến tính Bayesian với prior Gaussian cho hệ số: $\beta_j \sim N(0, \frac{\sigma^2}{\alpha})$. Hình phạt Ridge $\alpha\|\beta\|^2$ tương ứng log của prior này. Lasso tương ứng prior Laplace. Diễn giải Bayesian cung cấp cách có nguyên tắc để chọn $\alpha$.

### Q71: Quên chuẩn hóa đặc trưng trước Ridge/Lasso thì sao?

Hình phạt $\alpha\sum\beta_j^2$ phạt hệ số lớn. Không chuẩn hóa, đặc trưng thang lớn (SBP: 60–200) có hệ số nhỏ và đặc trưng thang nhỏ (Temperature: 34–41) có hệ số lớn. Lasso sẽ loại nhầm đặc trưng thang lớn.

### Q72: Xử lý biến phân loại 50 nhóm thế nào?

One-hot encoding tạo 49 cột — quản lý được. Với 500+ nhóm, dùng target encoding (thay mỗi nhóm bằng trung bình mục tiêu) hoặc embedding.

### Q73: Tiêu chí AIC/BIC là gì?

AIC = $n\log(MSE) + 2p$. BIC = $n\log(MSE) + p\log(n)$. Cả hai cân bằng độ khớp (MSE) với độ phức tạp ($p$). Thấp hơn là tốt hơn.

### Q74: Mô hình tham số và phi tham số khác nhau?

Mô hình tham số (Linear Regression) giả định dạng hàm cố định ($y = X\beta + \varepsilon$) với số tham số cố định. Mô hình phi tham số (k-NN, kernel regression) không giả định dạng cụ thể.

### Q75: Hai mô hình có cùng R², chọn mô hình nào?

Mô hình đơn giản hơn (Dao cạo Occam). Multiple LR ($R^2 = 0.5715$, 14 đặc trưng) được ưu tiên hơn Polynomial ($R^2 = 0.5731$, 119 đặc trưng). Cải thiện 0.0016 không biện minh cho 8.5× nhiều tham số hơn.

### Q76: Kỳ vọng của ước lượng OLS $\hat{\beta}$ là gì?

$E[\hat{\beta}] = (X^TX)^{-1}X^T E[y] = (X^TX)^{-1}X^T X\beta = \beta$. OLS **không chệch** — trung bình, nó khôi phục hệ số thực. Ridge chệch: $E[\hat{\beta}_{Ridge}] \neq \beta$.

### Q77: Phương sai của ước lượng OLS?

$\text{Var}(\hat{\beta}) = \sigma^2(X^TX)^{-1}$. Nếu $X^TX$ có trị riêng nhỏ (đa cộng tuyến), nghịch đảo có trị riêng lớn, phương sai hệ số lớn. Ridge thêm $\alpha I$, co nghịch đảo, giảm phương sai.

### Q78: Làm sao biết mô hình cần thêm dữ liệu hay thêm đặc trưng?

Chẩn đoán learning curve: Nếu hai đường đã hội tụ (như dự án chúng ta) → thêm dữ liệu không giúp. Cần đặc trưng tốt hơn hoặc mô hình phức tạp hơn. Nếu hai đường vẫn phân kỳ → thêm dữ liệu sẽ giúp.

### Q79: Giải thích toàn bộ pipeline trong một đoạn văn?

Chúng ta tải 3.000 hồ sơ bệnh nhân với 8 đặc trưng sinh hiệu từ Kaggle, kỹ thuật 6 đặc trưng tổng hợp lâm sàng (Shock Index, MAP...) mở rộng lên 14 tổng, chuẩn hóa tất cả bằng z-score, chia 80/20 train/test, huấn luyện 6 biến thể Linear Regression (Simple, Multiple, Polynomial, Ridge, Lasso, ElasticNet) trong đó Phương trình Chuẩn tắc $\beta = (X^TX)^{-1}X^Ty$ cho nghiệm dạng đóng tối ưu, đánh giá bằng R², MAE, RMSE, và Adjusted R², trực quan hóa 12 biểu đồ, và kết luận Multiple Linear Regression ($R^2 = 0.5715$) cung cấp cân bằng tốt nhất giữa độ chính xác và đơn giản cho triển khai lâm sàng.

### Q80: Nếu chỉ được nói MỘT điều với người phản biện về kết quả, đó là gì?

"Chỉ với sinh hiệu tiêu chuẩn, kết hợp qua kỹ thuật đặc trưng có cơ sở lâm sàng và Hồi quy Tuyến tính, có thể giải thích 57% biến thiên rủi ro sức khỏe bệnh nhân — cung cấp công cụ cảnh báo sớm minh bạch, diễn giải được, và triển khai ngay lập tức, không cần phần cứng chuyên dụng, không cần xét nghiệm, và không cần chuyên môn lâm sàng ngoài đo sinh hiệu tiêu chuẩn."

---

*Biên soạn cho VitalSignsAI V2 — Luận văn Cao học BV ĐHYD TP.HCM, Tháng 3/2026.*
*Dành cho học viên cao học ngành Xác suất & Thống kê muốn hiểu mọi công thức từ nền tảng.*
