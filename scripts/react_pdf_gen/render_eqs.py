"""Renders LaTeX equations to transparent PNGs for React-PDF insertion."""
import os
import matplotlib.pyplot as plt

EQ_DIR = r"E:\MGT_PINN\scripts\react_pdf_gen\eqs"
os.makedirs(EQ_DIR, exist_ok=True)

eqs = {
    "eq_dyn.png": (r"P_{t3} = P_{s3} \left[ 1 + \frac{\gamma(T_{t3}) - 1}{2} M_3^2 \right]^{\frac{\gamma(T_{t3})}{\gamma(T_{t3}) - 1}}, \quad M_3 = \frac{\dot{m}_a R_{air} T_{t3}}{P_{s3} A_3 \sqrt{\gamma R_{air} T_{s3}}}", 11),
    "eq_nasa_cp.png": (r"\frac{C_p(T)}{R} = a_1 T^{-2} + a_2 T^{-1} + a_3 + a_4 T + a_5 T^2 + a_6 T^3 + a_7 T^4", 11),
    "eq_nasa_h.png": (r"\frac{h(T)}{RT} = -a_1 T^{-2} + a_2 T^{-1} \ln T + a_3 + \frac{a_4}{2} T + \frac{a_5}{3} T^2 + \frac{a_6}{4} T^3 + \frac{a_7}{5} T^4 + \frac{b_1}{T}", 11),
    "eq_nasa_s.png": (r"\frac{s^0(T)}{R} = -\frac{a_1}{2} T^{-2} - a_2 T^{-1} + a_3 \ln T + a_4 T + \frac{a_5}{2} T^2 + \frac{a_6}{3} T^3 + \frac{a_7}{4} T^4 + b_2 + \Delta s_{offset}", 11),
    "eq_mix.png": (r"h_{gas}(T, \phi) = \frac{h_{air}(T) + \phi \cdot h_{prod}(T)}{1 + \phi}, \quad R_{mix} = \frac{R_{air} + \phi \cdot R_{prod}}{1 + \phi}", 10.5),
    "eq_nr.png": (r"T^{(k+1)} = T^{(k)} - \frac{\ln p_r(T^{(k)}) - \ln p_{r,target}}{\frac{C_p(T^{(k)})}{R \cdot T^{(k)}}}", 11),
    "eq_comp.png": (r"h_{t3} - h_{t2} = \frac{\Delta h_{c,ideal}}{\eta_{c,base} + \Delta \eta_c}, \quad \mathcal{P}_{comp} = \dot{m}_a (h_{t3} - h_{t2})", 11),
    "eq_recup.png": (r"\dot{m}_a \left[ h_{air}(T_{t34}) - h_{air}(T_{t3}) \right] = (\epsilon_{rec,base} + \Delta \epsilon_{rec}) \cdot \Delta h_{max,gas} \cdot \left( \frac{\dot{m}_a + W_f}{\dot{m}_a} \right) \frac{\bar{C}_{p,gas}}{\bar{C}_{p,air}}", 9.5),
    "eq_comb.png": (r"(\dot{m}_a + W_f) h_{gas}(T_{t4}, \phi) = \dot{m}_a h_{air}(T_{t34}) + W_f \cdot LHV \cdot \eta_{comb}", 11),
    "eq_turb.png": (r"p_{r,5s} = p_r(T_{t4}, \phi) \cdot \left(\frac{P_{t5}}{P_{t4}}\right), \quad \mathcal{P}_{turb} = (\dot{m}_a + W_f) (\eta_{t,base} + \Delta \eta_t) \left[ h_{gas}(T_{t4}, \phi) - h_{gas}(T_{t5s}, \phi) \right]", 9.5),
    "eq_rotor.png": (r"\mathcal{P}_{\mathrm{shaft,net}} = \mathcal{P}_{turb} - \mathcal{P}_{comp} - \mathcal{P}_{loss}(N), \quad \mathcal{P}_{loss}(N) = 4.65 \cdot \left(\frac{N}{240,000}\right)^{2.8} \text{ [kW]}", 11),
    "eq_r_comp.png": (r"\mathcal{R}_{comp} = \frac{(h_3 - h_2) - (h_{3s} - h_2) / (\eta_{c,base} + \Delta \eta_c)}{\max(h_3 - h_2, 10.0)} \quad \longrightarrow \quad 0", 11),
    "eq_r_recup.png": (r"\mathcal{R}_{recup} = \frac{\dot{m}_a (h_{34} - h_3) - (\epsilon_{rec,base} + \Delta \epsilon_{rec}) \cdot \Delta h_{max,gas} \cdot \left(\frac{\dot{m}_a + W_f}{\dot{m}_a}\right) \frac{\bar{C}_{p,gas}}{\bar{C}_{p,air}}}{\max(\dot{m}_a (h_{34} - h_3), 1.0)} \quad \longrightarrow \quad 0", 9.5),
    "eq_r_comb.png": (r"\mathcal{R}_{\mathrm{comb,turb}} = \frac{(\dot{m}_a + W_f) [ h_{gas}(\hat{T}_{t4}, \phi) - h_{gas}(T_{t5}, \phi) ] - [ \dot{m}_a (h_3 - h_2) + \mathcal{P}_{\mathrm{shaft,net}} + \mathcal{P}_{loss}(N) ]}{\max(\mathcal{P}_{turb}, 10.0)} \quad \longrightarrow \quad 0", 9.5),
    "eq_r_shaft.png": (r"\mathcal{R}_{shaft} = \frac{\mathcal{P}_{turb} - \mathcal{P}_{comp} - \mathcal{P}_{loss}(N) - \mathcal{P}_{elec} / \eta_{gen}}{\max(\mathcal{P}_{turb}, 10.0)} \quad \longrightarrow \quad 0", 11),
    "eq_l_bounds.png": (r"\mathcal{L}_{bounds} = \mathrm{Softplus}\left( \frac{\eta_c - \eta_{c,max}}{\tau} \right) + \mathrm{Softplus}\left( \frac{\eta_{c,min} - \eta_c}{\tau} \right) + \mathrm{Softplus}\left( \frac{\epsilon_{rec} - \epsilon_{max}}{\tau} \right)", 10.5),
    "eq_anneal.png": (r"\hat{\lambda}_k = \frac{\max_{\theta} \| \nabla_\theta \mathcal{L}_{data} \|}{\overline{\| \nabla_\theta \mathcal{R}_k \|} + \epsilon}, \quad \lambda_k^{(t+1)} = (1 - \alpha) \lambda_k^{(t)} + \alpha \cdot \text{clamp}(\hat{\lambda}_k, 0.05, 10.0)", 10.5),
    "eq_sensor.png": (r"z_{meas,i} = z_{true,i} + b_{zero,i} + d_{thermal,i} \cdot (T_{amb} - 288.15) + \mathcal{N}(0, \sigma_{jitter,i}^2)", 11),
}

for name, (latex, fsize) in eqs.items():
    fp = os.path.join(EQ_DIR, name)
    fig = plt.figure(figsize=(7.2, 0.95))
    plt.text(0.5, 0.5, f"${latex}$", fontsize=fsize, ha='center', va='center', color='#0F2537')
    plt.axis('off')
    plt.savefig(fp, dpi=300, bbox_inches='tight', transparent=True, pad_inches=0.04)
    plt.close(fig)

print(f"[+] Successfully rendered {len(eqs)} high-resolution LaTeX equation assets in {EQ_DIR}")
