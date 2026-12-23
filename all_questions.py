import math
import numpy as np
import matplotlib.pyplot as plt


# ==================== سؤال 1 ====================
def q1():
    print("\n########## Question 1 ##########")
    rng = np.random.default_rng(42)  # تولیدکننده عدد تصادفی

    for n in [1000, 5000, 10000]:
        die1 = rng.integers(1, 7, n)  # n پرتاب تاس اول (۱ تا ۶)
        die2 = rng.integers(1, 7, n)  # n پرتاب تاس دوم

        p_a = np.sum(die1 + die2 == 5) / n  # مجموع ۵
        p_b = np.sum(die1 == die2) / n      # دو تاس یکسان
        p_c = np.sum(die1 > die2) / n       # اولی بزرگتر

        print(f"n={n:5d}  P(A)={p_a:.4f}  P(B)={p_b:.4f}  P(C)={p_c:.4f}")

    print(f"Theory   P(A)={4/36:.4f}  P(B)={6/36:.4f}  P(C)={15/36:.4f}")


# ==================== سؤال 2 ====================
def q2():
    print("\n########## Question 2 ##########")
    rng = np.random.default_rng(42)

    def run(p):
        print(f"\n===== p(head) = {p} =====")
        # الف و ب: تعداد و فراوانی نسبی
        for n in [10, 100, 1000, 10000]:
            tosses = rng.random(n) < p  # True یعنی شیر
            heads = np.sum(tosses)
            tails = n - heads
            print(f"n={n:5d} heads={heads:5d} tails={tails:5d} "
                  f"f_head={heads/n:.4f} f_tail={tails/n:.4f}")

        # ج: حداقل یک شیر در n پرتاب
        print("At least one head:")
        trials = 10000  # تعداد تکرار کل آزمایش
        for n in [1, 2, 3, 5, 10, 100, 1000, 10000]:
            head_counts = rng.binomial(n, p, trials)  # تعداد شیر در هر آزمایش
            simulated = np.mean(head_counts > 0)
            theory = 1 - (1 - p) ** n
            print(f"n={n:5d} simulation={simulated:.4f} theory={theory:.4f}")

    run(0.5)  # سکه سالم
    run(0.7)  # د: سکه ناسالم

    # ه: نمودار فراوانی نسبی
    N = 10000
    x = np.arange(1, N + 1)
    for p in [0.5, 0.7]:
        tosses = rng.random(N) < p
        freq = np.cumsum(tosses) / x  # فراوانی نسبی تا هر پرتاب
        plt.plot(x, freq, label=f"p={p}")
        plt.axhline(p, color="black", linestyle="--")

    plt.xscale("log")
    plt.xlabel("Number of tosses")
    plt.ylabel("Relative frequency of heads")
    plt.legend()
    plt.show()


# ==================== سؤال 3 ====================
def q3():
    print("\n########## Question 3 ##########")
    rng = np.random.default_rng(42)
    sigma = 1.0   # در صورت سؤال داده نشده؛ قابل تغییر
    N = 100000

    # روش تبدیل معکوس: ساخت نمونه ریلی از عدد یکنواخت
    u = rng.random(N)
    samples = sigma * np.sqrt(-2 * np.log(1 - u))

    x = np.linspace(0, 5 * sigma, 500)
    pdf = (x / sigma**2) * np.exp(-x**2 / (2 * sigma**2))
    cdf = 1 - np.exp(-x**2 / (2 * sigma**2))

    print(f"Mean: simulation={samples.mean():.4f} theory={sigma*np.sqrt(np.pi/2):.4f}")
    print(f"Var : simulation={samples.var():.4f} theory={(2-np.pi/2)*sigma**2:.4f}")

    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.hist(samples, bins=80, density=True, label="simulation")
    plt.plot(x, pdf, label="theory")
    plt.title("PDF")
    plt.legend()

    plt.subplot(1, 2, 2)
    data = np.sort(samples)
    F = np.arange(1, N + 1) / N  # تابع توزیع تجربی
    plt.plot(data, F, label="simulation")
    plt.plot(x, cdf, "--", label="theory")
    plt.title("CDF")
    plt.legend()
    plt.show()


# ==================== سؤال 4 ====================
def q4():
    print("\n########## Question 4 ##########")
    rng = np.random.default_rng(42)
    N = 100000

    def draw(samples, title):
        print(f"{title:20s} mean={samples.mean():.4f} var={samples.var():.4f}")
        plt.figure(figsize=(10, 4))
        plt.subplot(1, 2, 1)
        plt.hist(samples, bins=80, density=True)  # تقریب چگالی
        plt.title("PDF: " + title)
        plt.subplot(1, 2, 2)
        plt.plot(np.sort(samples), np.arange(1, N + 1) / N)  # توزیع تجربی
        plt.title("CDF: " + title)

    # الف: نرمال. تابع normal انحراف معیار می‌گیرد، نه واریانس
    for mu, var in [(1, 4), (2, 10)]:
        draw(rng.normal(mu, np.sqrt(var), N), f"Normal({mu},{var})")

    # ب: مربع خی = مجموع مربعات n نرمال استاندارد
    for n in [2, 4, 6]:
        z = rng.standard_normal((N, n))
        draw(np.sum(z**2, axis=1), f"Chi-square n={n}")

    plt.show()


# ==================== سؤال 5 ====================
def q5():
    print("\n########## Question 5 ##########")
    rng = np.random.default_rng(42)
    N = 100000

    # scale برابر است با 1/lambda
    X = rng.exponential(1 / 1, N)
    Y = rng.exponential(1 / 2, N)
    Z = X + Y

    z = np.linspace(0, 8, 500)
    pdf = 2 * (np.exp(-z) - np.exp(-2 * z))
    cdf = (1 - np.exp(-z)) ** 2

    print(f"Mean: simulation={Z.mean():.4f} theory={1 + 1/2:.4f}")
    print(f"Var : simulation={Z.var():.4f} theory={1 + 1/4:.4f}")
    print(f"P(Z<=1): simulation={np.mean(Z <= 1):.4f} theory={(1-np.exp(-1))**2:.4f}")

    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.hist(Z, bins=100, density=True, label="simulation")
    plt.plot(z, pdf, label="theory")
    plt.xlim(0, 8)
    plt.title("PDF of Z")
    plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(np.sort(Z), np.arange(1, N + 1) / N, label="simulation")
    plt.plot(z, cdf, "--", label="theory")
    plt.xlim(0, 8)
    plt.title("CDF of Z")
    plt.legend()
    plt.show()


# ==================== سؤال 6 ====================
def q6():
    print("\n########## Question 6 ##########")
    rng = np.random.default_rng(42)
    N = 100000
    mu = 0.5                    # میانگین یکنواخت (0,1)
    sigma = math.sqrt(1 / 12)   # انحراف معیار

    z = np.linspace(-4, 4, 400)
    pdf = np.exp(-z**2 / 2) / math.sqrt(2 * math.pi)
    cdf = np.array([0.5 * (1 + math.erf(v / math.sqrt(2))) for v in z])

    fig, axes = plt.subplots(4, 2, figsize=(9, 10))

    for row, n in enumerate([4, 6, 8, 10]):
        X = rng.random((N, n))  # N سطر، هر سطر n متغیر
        Zn = (X.sum(axis=1) - n * mu) / (sigma * math.sqrt(n))
        print(f"n={n:2d} mean={Zn.mean():.4f} var={Zn.var():.4f} "
              f"P(Z<=1)={np.mean(Zn <= 1):.4f}")

        axes[row, 0].hist(Zn, bins=60, density=True)
        axes[row, 0].plot(z, pdf)
        axes[row, 0].set_title(f"PDF, n={n}")
        axes[row, 1].plot(np.sort(Zn), np.arange(1, N + 1) / N)
        axes[row, 1].plot(z, cdf, "--")
        axes[row, 1].set_title(f"CDF, n={n}")

    print(f"Normal theory P(Z<=1)={0.5*(1+math.erf(1/math.sqrt(2))):.4f}")
    plt.tight_layout()
    plt.show()


# ==================== سؤال 7 ====================
def q7():
    print("\n########## Question 7 ##########")
    rng = np.random.default_rng(42)
    N = 100000

    def binom_pmf(k, n, p):
        return math.comb(n, k) * p**k * (1 - p)**(n - k)

    def poisson_pmf(k, lam):
        # محاسبه با لگاریتم تا عدد خیلی بزرگ ساخته نشود
        return math.exp(k * math.log(lam) - lam - math.lgamma(k + 1))

    def normal_pdf(x, mu, var):
        return math.exp(-(x - mu)**2 / (2 * var)) / math.sqrt(2 * math.pi * var)

    # مقادیر n و p در سؤال داده نشده؛ نمونه انتخابی
    for n, p in [(10, 0.5), (20, 0.3), (1000, 0.003), (100, 0.5)]:
        X = rng.binomial(n, p, N)
        mu = n * p
        var = n * p * (1 - p)
        k = np.arange(0, X.max() + 1)

        sim = np.bincount(X) / N  # جرم احتمال شبیه‌سازی‌شده
        b = np.array([binom_pmf(int(i), n, p) for i in k])
        po = np.array([poisson_pmf(int(i), mu) for i in k])
        no = np.array([normal_pdf(i, mu, var) for i in k])

        print(f"\nn={n}, p={p}")
        print(f"mean: sim={X.mean():.3f} theory={mu:.3f} | var: sim={X.var():.3f} theory={var:.3f}")
        print(f"max error: sim={np.max(abs(sim-b)):.4f} "
              f"poisson={np.max(abs(po-b)):.4f} normal={np.max(abs(no-b)):.4f}")

        plt.figure()
        plt.bar(k, sim, alpha=0.4, label="simulation")
        plt.plot(k, b, "o", label="binomial")
        plt.plot(k, po, "x--", label="poisson")
        plt.plot(k, no, label="normal")
        plt.title(f"n={n}, p={p}")
        plt.legend()

    plt.show()