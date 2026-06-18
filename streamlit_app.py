import math

import matplotlib.pyplot as plt
import streamlit as st


def exponential_taylor_sum(lambda_value, x_value, n_value):
    total = 1.0
    term = 1.0

    for n in range(1, n_value + 1):
        term *= (-lambda_value * x_value) / n
        total += term

    return total


def sigmoid_with_taylor(lambda_value, x_value, n_value):
    exp_approximation = exponential_taylor_sum(lambda_value, x_value, n_value)
    denominator = 1 + exp_approximation

    if denominator == 0:
        return None, exp_approximation

    return 1 / denominator, exp_approximation


st.set_page_config(page_title="Taylor Serisi ile Sigmoid", page_icon="Σ", layout="centered")

st.markdown("""
<div style='text-align: center; padding: 10px; border: 1px solid #ddd; border-radius: 8px; margin-bottom: 20px;'>
    <b>Üniversite:</b> Nişantaşı Üniversitesi &nbsp;|&nbsp;
    <b>Öğrenci:</b> Rayan Aksu &nbsp;|&nbsp;
    <b>Öğrenci No:</b> 20251556003 &nbsp;|&nbsp;
    <b>Ders Sorumlusu:</b> Prof. Dr. Hüseyin Irmak
</div>
""", unsafe_allow_html=True)

st.title("Taylor Serisi ile Sigmoid Fonksiyonu")
st.write("Bu uygulama S(x) = 1 / (1 + e^(-λx)) fonksiyonunu Taylor serisiyle yaklaşık hesaplar.")

lambda_value = st.number_input("Lambda değeri (λ)", min_value=0.0, value=1.0, step=0.1)
x_value = st.number_input("X değeri", value=1.0, step=0.1)
max_n = st.slider("Maksimum n değeri", min_value=1, max_value=100, value=100)

selected_n_values = [0, 1, 2, 3, 5, 10, 20, 50, 100]
selected_n_values = [n for n in selected_n_values if n <= max_n]
if max_n not in selected_n_values:
    selected_n_values.append(max_n)
selected_n_values = sorted(set(selected_n_values))

exact_value = 1 / (1 + math.exp(-lambda_value * x_value))

rows = []
plot_n = []
plot_s = []

for n_value in selected_n_values:
    result, exp_approximation = sigmoid_with_taylor(lambda_value, x_value, n_value)
    if result is None:
        rows.append(
            {
                "n": n_value,
                "Taylor e^(-λx)": f"{exp_approximation:.10f}",
                "S_n(x)": "Tanımsız",
                "Mutlak hata": "-",
            }
        )
        continue

    rows.append(
        {
            "n": n_value,
            "Taylor e^(-λx)": f"{exp_approximation:.10f}",
            "S_n(x)": f"{result:.10f}",
            "Mutlak hata": f"{abs(result - exact_value):.10e}",
        }
    )
    plot_n.append(n_value)
    plot_s.append(result)

st.subheader("Sonuç Tablosu")
st.table(rows)

st.subheader("Grafik")
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(plot_n, plot_s, marker="o", linewidth=2, label="Taylor yaklaşımı")
ax.axhline(exact_value, color="orange", linestyle="--", linewidth=2, label="Gerçek sigmoid değeri")
ax.set_xlabel("n değeri")
ax.set_ylabel("S(x)")
ax.grid(True, linestyle="--", alpha=0.4)
ax.legend()
st.pyplot(fig)

st.info(f"Gerçek sigmoid değeri: {exact_value:.10f}")
