
import math

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

plt.rcParams.update({
    "figure.facecolor": "#f4f7fb",
    "axes.facecolor": "#ffffff",
    "axes.edgecolor": "#cbd5e1",
    "axes.labelcolor": "#334155",
    "axes.titlecolor": "#0f172a",
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.grid": True,
    "axes.axisbelow": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.prop_cycle": plt.cycler(color=[
        "#2563eb", "#f97316", "#10b981", "#8b5cf6", "#ec4899",
    ]),
    "grid.color": "#cbd5e1",
    "grid.linestyle": ":",
    "grid.alpha": 0.65,
    "legend.frameon": False,
    "lines.linewidth": 2,
})

# مولد عدد تصادفی با seed ثابت تا نتایج هر بار اجرا یکسان باشند
rng = np.random.default_rng(seed=42)


# ---------------------------------------------------------------------------
# توابع کمکی
# ---------------------------------------------------------------------------
def standard_normal(size):
    """اعداد نرمال استاندارد با روش Box-Muller (فقط از اعداد یکنواخت ساخته می‌شوند)"""
    u1 = 1.0 - rng.random(size)  # بازه (0, 1] تا log(0) پیش نیاید
    u2 = rng.random(size)
    return np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2)


def toss_coin(size, p=0.5):
    """پرتاب سکه با احتمال شیر p؛ True یعنی شیر و False یعنی خط"""
    return rng.random(size) < p


def simulate_binomial(n, p, M):
    """M بار اجرای آزمایش دوجمله‌ای؛ هر اجرا جمع n آزمایش برنولی مستقل است"""
    return (rng.random((M, n)) < p).sum(axis=1)


# ===========================================================================
# سوال ۱: فرکانس نسبی در پرتاب دو تاس
#   A : مجموع دو تاس برابر ۵ باشد
#   B : نتایج دو تاس یکسان باشد
#   C : نتیجه تاس اول بزرگ‌تر از تاس دوم باشد
#   P(A) = lim n_A / n   وقتی n به بی‌نهایت میل کند
# ===========================================================================
def question1():
    print("\n" + "=" * 60)
    print("Q1 - Relative frequency in rolling two dice")
    print("=" * 60)
    print(f"{'n':>7} {'P(A)':>10} {'P(B)':>10} {'P(C)':>10}")
    for n in [1000, 5000, 10000]:
        d1 = rng.integers(1, 7, size=n)  # نتیجه تاس اول
        d2 = rng.integers(1, 7, size=n)  # نتیجه تاس دوم
        fA = np.sum(d1 + d2 == 5) / n    # فراوانی نسبی A
        fB = np.sum(d1 == d2) / n        # فراوانی نسبی B
        fC = np.sum(d1 > d2) / n         # فراوانی نسبی C
        print(f"{n:>7} {fA:>10.4f} {fB:>10.4f} {fC:>10.4f}")
    # مقادیر نظری: شمارش حالت‌ها از ۳۶ حالت ممکن
    print(f"{'theory':>7} {4 / 36:>10.4f} {6 / 36:>10.4f} {15 / 36:>10.4f}")
    print("(A: 4/36 ,  B: 6/36 ,  C: 15/36)")


# ===========================================================================
# سوال ۲: پرتاب سکه
# ===========================================================================
def question2():
    print("\n" + "=" * 60)
    print("Q2 - Coin tossing")
    print("=" * 60)

    # الف و ب: تعداد شیر و خط و فراوانی نسبی هر کدام (سکه سالم)
    print("Part (a,b): fair coin - counts and relative frequencies")
    print(f"{'n':>7} {'heads':>8} {'tails':>8} {'f(heads)':>10} {'f(tails)':>10}")
    for n in [10, 100, 1000, 10000]:
        heads = int(np.sum(toss_coin(n, p=0.5)))
        tails = n - heads
        print(f"{n:>7} {heads:>8} {tails:>8} {heads / n:>10.4f} {tails / n:>10.4f}")

    # ج: P(حداقل یک شیر در n پرتاب متوالی) با شبیه‌سازی و مقایسه با 1 - (1/2)^n
    print("\nPart (c): P(at least one head in n consecutive tosses)")
    print(f"{'n':>4} {'simulation':>12} {'theory':>10} {'abs. error':>12}")
    M = 10000  # تعداد تکرار؛ هر تکرار یک دنباله n پرتابی است
    for n in [1, 2, 3, 4, 5, 6, 8, 10]:
        sequences = toss_coin((M, n), p=0.5)  # M دنباله‌ی n‌تایی
        sim = np.mean(sequences.any(axis=1))  # نسبت دنباله‌هایی با حداقل یک شیر
        theo = 1 - 0.5 ** n
        print(f"{n:>4} {sim:>12.4f} {theo:>10.4f} {abs(sim - theo):>12.4f}")

    # د: سکه ناسالم با p = 0.7 در مقایسه با سکه سالم
    print("\nPart (d): heads frequency, fair coin (p=0.5) vs unfair coin (p=0.7)")
    print(f"{'n':>7} {'fair':>10} {'unfair':>10}")
    for n in [10, 100, 1000, 10000]:
        f_fair = np.sum(toss_coin(n, 0.5)) / n
        f_unfair = np.sum(toss_coin(n, 0.7)) / n
        print(f"{n:>7} {f_fair:>10.4f} {f_unfair:>10.4f}")
    print("theory:  fair = 0.5 ,  unfair = 0.7")

    # ه: نمودار فراوانی نسبی شیر بر حسب تعداد تکرار آزمایش
    N = 10000
    k = np.arange(1, N + 1)
    rel_fair = np.cumsum(toss_coin(N, 0.5)) / k    # فراوانی نسبی شیر تا پرتاب k ام
    rel_unfair = np.cumsum(toss_coin(N, 0.7)) / k

    plt.figure(figsize=(9, 5))
    plt.plot(k, rel_fair, label="fair coin (p = 0.5)")
    plt.plot(k, rel_unfair, label="unfair coin (p = 0.7)")
    plt.axhline(0.5, color="C0", linestyle="--")
    plt.axhline(0.7, color="C1", linestyle="--")
    plt.xscale("log")
    plt.xlabel("number of repetitions (n)")
    plt.ylabel("relative frequency of heads")
    plt.title("Relative frequency of heads vs number of tosses")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.show()
    # تفسیر: در تعداد پرتاب‌های کم، فراوانی نسبی نوسان زیادی دارد. با افزایش n
    # فراوانی نسبی به احتمال واقعی شیر (0.5 برای سکه سالم و 0.7 برای سکه ناسالم)
    # نزدیک می‌شود؛ این همان قانون اعداد بزرگ و توجیه تعریف فرکانس نسبی است.


# ===========================================================================
# سوال ۳: توزیع ریلی
#   f(x) = (x / σ²) exp(-x² / (2σ²)),   x > 0
#   F(x) = 1 - exp(-x² / (2σ²))
# ===========================================================================
def question3():
    print("\n" + "=" * 60)
    print("Q3 - Rayleigh distribution")
    print("=" * 60)
    N = 100000
    sigmas = [1.0, 2.0]
    fig, axes = plt.subplots(len(sigmas), 2, figsize=(12, 9))
    print(f"{'sigma':>6} {'mean sim':>10} {'mean th.':>10} "
          f"{'var sim':>10} {'var th.':>10} {'KS stat':>10}")
    for row, sigma in enumerate(sigmas):
        # شبیه‌سازی با روش وارون‌سازی: F(x) = U  ->  x = σ * sqrt(-2 ln(1 - U))
        u = 1.0 - rng.random(N)
        samples = sigma * np.sqrt(-2.0 * np.log(u))

        x = np.linspace(0, 4 * sigma, 400)
        pdf = (x / sigma**2) * np.exp(-x**2 / (2 * sigma**2))
        cdf = 1 - np.exp(-x**2 / (2 * sigma**2))

        # چگالی: هیستوگرام شبیه‌سازی و منحنی نظری
        ax = axes[row, 0]
        ax.hist(samples, bins=80, range=(0, 4 * sigma), density=True,
                alpha=0.5, label="simulation")
        ax.plot(x, pdf, "r", lw=2, label="theory")
        ax.set_title(f"Rayleigh PDF (sigma={sigma})")
        ax.set_xlabel("x")
        ax.legend()

        # تابع توزیع: CDF تجربی و منحنی نظری
        ax = axes[row, 1]
        xs = np.sort(samples)
        ax.plot(xs[::100], np.arange(1, N + 1)[::100] / N, label="empirical CDF")
        ax.plot(x, cdf, "r", lw=2, label="theory")
        ax.set_title(f"Rayleigh CDF (sigma={sigma})")
        ax.set_xlabel("x")
        ax.legend()

        mean_th = sigma * math.sqrt(math.pi / 2)
        var_th = (4 - math.pi) / 2 * sigma**2
        ks = stats.kstest(samples, "rayleigh", args=(0, sigma)).statistic
        print(f"{sigma:>6} {samples.mean():>10.4f} {mean_th:>10.4f} "
              f"{samples.var():>10.4f} {var_th:>10.4f} {ks:>10.5f}")
    plt.tight_layout()
    plt.show()
    # تفسیر: شبیه‌سازی و روابط نظری بر هم منطبق‌اند (مقدار KS کوچک است).
    # مد توزیع در x = σ و مقدار آن e^(-1/2) / σ ≈ 0.607 / σ است. با افزایش σ،
    # توزیع پهن‌تر و میانگین آن بزرگ‌تر می‌شود.


# ===========================================================================
# سوال ۴: شبیه‌سازی توزیع نرمال و مربع خی
# ===========================================================================
def question4():
    print("\n" + "=" * 60)
    print("Q4 - Normal and chi-square distributions")
    print("=" * 60)
    N = 100000

    # الف) نرمال با (μ = 2, σ² = 10) و (μ = 1, σ² = 4)
    # توجه: پارامتر scale در scipy همان انحراف معیار یعنی sqrt(واریانس) است
    print("Part (a): normal distribution")
    print(f"{'mu':>5} {'var':>6} {'mean sim':>10} {'var sim':>10} {'KS stat':>10}")
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for row, (mu, var) in enumerate([(2.0, 10.0), (1.0, 4.0)]):
        sigma = math.sqrt(var)
        samples = mu + sigma * standard_normal(N)  # X = μ + σZ

        x = np.linspace(mu - 4 * sigma, mu + 4 * sigma, 400)
        ax = axes[row, 0]
        ax.hist(samples, bins=100, density=True, alpha=0.5, label="simulation")
        ax.plot(x, stats.norm.pdf(x, loc=mu, scale=sigma), "r", lw=2, label="theory")
        ax.set_title(f"Normal PDF (mu={mu}, var={var})")
        ax.legend()

        ax = axes[row, 1]
        xs = np.sort(samples)
        ax.plot(xs[::100], np.arange(1, N + 1)[::100] / N, label="empirical CDF")
        ax.plot(x, stats.norm.cdf(x, loc=mu, scale=sigma), "r", lw=2, label="theory")
        ax.set_title(f"Normal CDF (mu={mu}, var={var})")
        ax.legend()

        ks = stats.kstest(samples, lambda t: stats.norm.cdf(t, loc=mu, scale=sigma)).statistic
        print(f"{mu:>5} {var:>6} {samples.mean():>10.4f} {samples.var():>10.4f} {ks:>10.5f}")
    plt.tight_layout()
    plt.show()

    # ب) مربع خی با n درجه آزادی: Y = Z1² + Z2² + ... + Zn²  (Z ها نرمال استاندارد مستقل)
    print("\nPart (b): chi-square distribution built from standard normals")
    print(f"{'n':>5} {'mean sim':>10} {'mean th.':>10} "
          f"{'var sim':>10} {'var th.':>10} {'KS stat':>10}")
    fig, axes = plt.subplots(3, 2, figsize=(12, 11))
    for row, n in enumerate([2, 4, 6]):
        Z = standard_normal((N, n))
        Y = np.sum(Z**2, axis=1)

        x = np.linspace(0, n + 6 * math.sqrt(2 * n), 400)
        ax = axes[row, 0]
        ax.hist(Y, bins=100, range=(0, x[-1]), density=True, alpha=0.5, label="simulation")
        ax.plot(x, stats.chi2.pdf(x, df=n), "r", lw=2, label="theory")
        ax.set_title(f"Chi-square PDF (n={n})")
        ax.legend()

        ax = axes[row, 1]
        xs = np.sort(Y)
        ax.plot(xs[::100], np.arange(1, N + 1)[::100] / N, label="empirical CDF")
        ax.plot(x, stats.chi2.cdf(x, df=n), "r", lw=2, label="theory")
        ax.set_title(f"Chi-square CDF (n={n})")
        ax.legend()

        ks = stats.kstest(Y, lambda t: stats.chi2.cdf(t, df=n)).statistic
        print(f"{n:>5} {Y.mean():>10.4f} {n:>10.4f} {Y.var():>10.4f} {2 * n:>10.4f} {ks:>10.5f}")
    plt.tight_layout()
    plt.show()
    # تفسیر: هر دو توزیع نرمال شبیه‌سازی‌شده بر منحنی نظری منطبق‌اند.
    # برای مربع خی میانگین n و واریانس 2n است. با افزایش n توزیع به سمت راست می‌رود،
    # متقارن‌تر می‌شود و برای n بزرگ به نرمال نزدیک می‌شود.


# ===========================================================================
# سوال ۵: جمع دو متغیر نمایی مستقل
#   X ~ Exp(λ1 = 1),  Y ~ Exp(λ2 = 2),  Z = X + Y
#   در numpy پارامتر scale همان 1/λ است (میانگین توزیع نمایی = 1/λ)
# ===========================================================================
def question5():
    print("\n" + "=" * 60)
    print("Q5 - Z = X + Y with X ~ Exp(1) and Y ~ Exp(2)")
    print("=" * 60)
    lam1, lam2 = 1.0, 2.0
    N = 200000
    X = rng.exponential(scale=1 / lam1, size=N)
    Y = rng.exponential(scale=1 / lam2, size=N)
    Z = X + Y

    # توزیع نظری Z (چون λ1 ≠ λ2، به آن توزیع hypoexponential می‌گویند)
    def pdf_Z(t):
        return lam1 * lam2 / (lam2 - lam1) * (np.exp(-lam1 * t) - np.exp(-lam2 * t))

    def cdf_Z(t):
        return 1 - (lam2 * np.exp(-lam1 * t) - lam1 * np.exp(-lam2 * t)) / (lam2 - lam1)

    z = np.linspace(0, 8, 500)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].hist(Z, bins=120, range=(0, 8), density=True, alpha=0.5, label="simulation of Z")
    axes[0].plot(z, pdf_Z(z), "r", lw=2, label="theory f_Z(z)")
    axes[0].set_title("PDF of Z = X + Y")
    axes[0].set_xlabel("z")
    axes[0].legend()

    xs = np.sort(Z)
    axes[1].plot(xs[::100], np.arange(1, N + 1)[::100] / N, label="empirical CDF")
    axes[1].plot(z, cdf_Z(z), "r", lw=2, label="theory F_Z(z)")
    axes[1].set_title("CDF of Z = X + Y")
    axes[1].set_xlabel("z")
    axes[1].legend()
    plt.tight_layout()

    mean_th = 1 / lam1 + 1 / lam2
    var_th = 1 / lam1**2 + 1 / lam2**2
    print(f"mean : simulation = {Z.mean():.4f},  theory = {mean_th:.4f}")
    print(f"var  : simulation = {Z.var():.4f},  theory = {var_th:.4f}")
    print(f"KS statistic vs theoretical CDF = {stats.kstest(Z, cdf_Z).statistic:.5f}")
    plt.show()
    # بحث: Z توزیع نمایی نیست. چگالی آن در z = 0 برابر صفر است (نه λ)، سپس در
    # z = ln(λ2/λ1)/(λ2-λ1) = ln 2 ≈ 0.69 به بیشینه می‌رسد و بعد به آرامی به صفر میل می‌کند.
    # این توزیع جمع دو متغیر نمایی با نرخ‌های متفاوت است؛ اگر λ1 = λ2 بود به توزیع
    # گامای (2, λ) یا ارلانگ تبدیل می‌شد. دم توزیع Z با نرخ کوچک‌تر λ1 = 1 تعیین می‌شود.


# ===========================================================================
# سوال ۶: قضیه حد مرکزی
#   X_i ~ Uniform(0, 1)  =>  μ = 0.5 ،  σ² = 1/12
#   Z_n = (X_1 + ... + X_n - nμ) / (σ√n)  ->  N(0, 1)
# ===========================================================================
def question6():
    print("\n" + "=" * 60)
    print("Q6 - Central limit theorem (uniform(0,1) variables)")
    print("=" * 60)
    mu, var = 0.5, 1 / 12          # میانگین و واریانس توزیع یکنواخت (0, 1)
    sigma = math.sqrt(var)
    M = 50000                      # تعداد تکرار شبیه‌سازی برای هر n
    z = np.linspace(-4, 4, 400)

    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    print(f"{'n':>4} {'KS stat vs N(0,1)':>20}")
    for col, n in enumerate([4, 6, 8, 10]):
        U = rng.random((M, n))  # M بار، هر بار n متغیر یکنواخت مستقل
        Zn = (U.sum(axis=1) - n * mu) / (sigma * math.sqrt(n))

        ax = axes[0, col]
        ax.hist(Zn, bins=80, range=(-4, 4), density=True, alpha=0.5, label="simulation")
        ax.plot(z, stats.norm.pdf(z), "r", lw=2, label="N(0,1) PDF")
        ax.set_title(f"PDF of Z_n, n = {n}")
        ax.legend()

        ax = axes[1, col]
        xs = np.sort(Zn)
        ax.plot(xs[::50], np.arange(1, M + 1)[::50] / M, label="empirical CDF")
        ax.plot(z, stats.norm.cdf(z), "r", lw=2, label="N(0,1) CDF")
        ax.set_title(f"CDF of Z_n, n = {n}")
        ax.legend()

        ks = stats.kstest(Zn, "norm").statistic
        print(f"{n:>4} {ks:>20.5f}")
    plt.tight_layout()
    plt.show()
    # تفسیر: با افزایش n، هیستوگرام Z_n به منحنی زنگوله‌ای نرمال استاندارد نزدیک‌تر
    # می‌شود و فاصله KS (بیشینه اختلاف دو تابع توزیع) به طور کلی کم‌تر می‌شود
    # (تفاوت‌های کوچک بین n ها ناشی از نوسان شبیه‌سازی است). حتی برای n = 4
    # تقریب قابل قبولی دیده می‌شود؛ یعنی جمع چند متغیر یکنواخت مستقل تقریباً نرمال است.


# ===========================================================================
# سوال ۷: توزیع دوجمله‌ای X ~ B(n, p)
# ===========================================================================
def question7():
    print("\n" + "=" * 60)
    print("Q7 - Binomial distribution and its approximations")
    print("=" * 60)

    # الف) شبیه‌سازی X برای چند زوج (n, p) و رسم تابع جرم احتمال (PMF)
    print("Part (a): simulated mean/variance vs theory")
    print(f"{'n':>5} {'p':>6} {'mean sim':>10} {'np':>8} {'var sim':>10} {'np(1-p)':>10}")
    cases = [(10, 0.3), (20, 0.5), (50, 0.1), (100, 0.5)]
    M = 20000
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for ax, (n, p) in zip(axes.ravel(), cases):
        X = simulate_binomial(n, p, M)
        ks = np.arange(n + 1)
        sim_pmf = np.bincount(X, minlength=n + 1) / M  # فراوانی نسبی هر مقدار k
        ax.bar(ks, sim_pmf, alpha=0.6, label="simulation")
        ax.plot(ks, stats.binom.pmf(ks, n, p), "ro", label="theory")
        ax.set_title(f"PMF of B(n={n}, p={p})")
        ax.set_xlabel("k")
        ax.legend()
        print(f"{n:>5} {p:>6} {X.mean():>10.4f} {n * p:>8.2f} "
              f"{X.var():>10.4f} {n * p * (1 - p):>10.4f}")
    plt.tight_layout()
    plt.show()
    # تفسیر: میانگین و واریانس شبیه‌سازی‌شده با np و np(1-p) تطابق دارند و PMF
    # شبیه‌سازی‌شده روی منحنی نظری می‌افتد. با بزرگ‌تر شدن n شکل زنگوله‌ای‌تر می‌شود
    # و وقتی p از 0.5 دور است (مثلاً p = 0.1) توزیع چوله است.

    # ب) تقریب پواسون برای n بزرگ و p کوچک با λ = np
    # λ را ثابت (= 5) نگه داشته‌ایم تا اثر کوچک یا بزرگ بودن p را ببینیم
    print("\nPart (b): binomial vs Poisson with lambda = np")
    print(f"{'n':>6} {'p':>7} {'lambda':>8} {'TV distance':>13}")
    cases_pois = [(1000, 0.005), (100, 0.05), (10, 0.5)]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, (n, p) in zip(axes, cases_pois):
        lam = n * p
        ks = np.arange(0, 21)
        ax.bar(ks - 0.2, stats.binom.pmf(ks, n, p), width=0.4, label=f"B({n}, {p})")
        ax.bar(ks + 0.2, stats.poisson.pmf(ks, lam), width=0.4, label=f"Poisson({lam:g})")
        ax.set_title(f"n={n}, p={p}, lambda={lam:g}")
        ax.set_xlabel("k")
        ax.legend()
        # فاصله کل تغییرات بین دو توزیع (نصف مجموع قدر مطلق اختلاف PMF ها)
        k_all = np.arange(0, max(n, 60) + 1)
        tv = 0.5 * np.sum(np.abs(stats.binom.pmf(k_all, n, p) - stats.poisson.pmf(k_all, lam)))
        print(f"{n:>6} {p:>7} {lam:>8.2f} {tv:>13.5f}")
    plt.tight_layout()
    plt.show()
    # تفسیر: هرچه n بزرگ‌تر و p کوچک‌تر باشد، دو توزیع بر هم منطبق‌ترند (TV کوچک‌تر).
    # برای (10, 0.5) با وجود λ = 5 تقریب پواسون خوب نیست، چون واریانس دوجمله‌ای
    # np(1-p) = 2.5 با واریانس پواسون (برابر 5) تفاوت زیادی دارد.

    # ج) تقریب نرمال: X ≈ N(np, np(1-p)) با تصحیح پیوستگی
    #    P(X = k) ≈ Φ((k + 0.5 - μ)/σ) - Φ((k - 0.5 - μ)/σ)
    print("\nPart (c): binomial vs normal approximation (with continuity correction)")
    print(f"{'n':>6} {'p':>6} {'np':>8} {'n(1-p)':>8} {'max |error|':>13}")
    cases_norm = [(100, 0.5), (100, 0.1), (100, 0.02)]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, (n, p) in zip(axes, cases_norm):
        mu = n * p
        sd = math.sqrt(n * p * (1 - p))
        ks = np.arange(0, n + 1)
        exact = stats.binom.pmf(ks, n, p)
        approx = stats.norm.cdf(ks + 0.5, mu, sd) - stats.norm.cdf(ks - 0.5, mu, sd)
        ax.bar(ks, exact, alpha=0.5, label=f"exact B({n}, {p})")
        ax.plot(ks, approx, "r.-", label="normal approximation")
        ax.set_title(f"n={n}, p={p}")
        ax.set_xlabel("k")
        ax.legend()
        print(f"{n:>6} {p:>6} {mu:>8.2f} {n * (1 - p):>8.2f} "
              f"{np.max(np.abs(exact - approx)):>13.5f}")
    plt.tight_layout()
    plt.show()
    # تفسیر: برای p = 0.5 و n = 100 تقریب نرمال بسیار خوب است. وقتی np کوچک است
    # (p = 0.02 و np = 2) توزیع دوجمله‌ای چوله است و تقریب نرمال خطای محسوسی دارد.

    # د) شرایط مناسب بودن تقریب‌ها (جمع‌بندی بخش‌های بالا)
    print("\nPart (d): when are the approximations appropriate?")
    print("Poisson: n large (n >= 20) and p small (p <= 0.05), with lambda = np moderate.")
    print("  Total-variation error is at most about n*p^2 (Le Cam's bound).")
    print("Normal : np >= 5 and n(1-p) >= 5 (or np(1-p) >= 10); best when p is near 0.5.")
    print("  Use the continuity correction when approximating P(X = k) or P(X <= k).")


if __name__ == "__main__":
    question1()
    question2()
    question3()
    question4()
    question5()
    question6()
    question7()
    print("\nAll questions finished.")