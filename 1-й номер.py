import math
import numpy as np
import xml.etree.ElementTree as ET
import matplotlib.pyplot as plt
import os

class RCSCalculator:
    def __init__(self, diameter):
        self.diameter = diameter
        self.radius = diameter / 2
    
    def spherical_jn(self, n, x):
        if x == 0:
            return 1.0 if n == 0 else 0.0
        if n == 0:
            return math.sin(x) / x
        elif n == 1:
            return math.sin(x) / (x**2) - math.cos(x) / x
        else:
            return ((2*n - 1) / x) * self.spherical_jn(n-1, x) - self.spherical_jn(n-2, x)
    
    def spherical_yn(self, n, x):
        if x == 0:
            return -float('inf') if n == 0 else float('inf')
        if n == 0:
            return -math.cos(x) / x
        elif n == 1:
            return -math.cos(x) / (x**2) - math.sin(x) / x
        else:
            return ((2*n - 1) / x) * self.spherical_yn(n-1, x) - self.spherical_yn(n-2, x)
    
    def calculate_rcs(self, frequency):
        c = 3e8 
        wavelength = c / frequency
        k = 2 * math.pi / wavelength 
        kr = k * self.radius
        if kr < 0.1:
            return math.pi * self.radius**2 * (kr)**4
        if kr > 10:
            return math.pi * self.radius**2
        sigma = 0
        n_max = min(50, int(2 * kr + 10))
        
        for n in range(1, n_max + 1):
            try:
                jn = self.spherical_jn(n, kr)
                jn_minus = self.spherical_jn(n-1, kr) if n >= 1 else self.spherical_jn(0, kr)
                jn_deriv = jn_minus - (n + 1) * jn / kr if kr != 0 else 0
                
                yn = self.spherical_yn(n, kr)
                yn_minus = self.spherical_yn(n-1, kr) if n >= 1 else self.spherical_yn(0, kr)
                yn_deriv = yn_minus - (n + 1) * yn / kr if kr != 0 else 0
                
                hn1 = jn + 1j * yn
                hn1_deriv = jn_deriv + 1j * yn_deriv
                
                an = (kr * jn_deriv) / (kr * hn1_deriv) if abs(jn) > 1e-10 and abs(hn1_deriv) > 1e-10 else 0
                bn = (kr * jn) / (kr * hn1) if abs(jn_deriv) > 1e-10 and abs(hn1) > 1e-10 else 0
                
                term = ((-1) ** n) * (2*n + 1) * (bn - an)
                sigma += term
                
                if n > 3 and abs(term) < 1e-6 * abs(sigma):
                    break
                    
            except (OverflowError, ZeroDivisionError):
                break
        
        rcs = (wavelength ** 2 / math.pi) * abs(sigma) ** 2
        return max(rcs, 1e-20)

def read_parameters_from_file(filename):
    print(f"Чтение параметров из {filename}")
    if not os.path.exists(filename):
        print(f"Файл {filename} не найден!")
        return None, None, None
    try:
        with open(filename, 'r') as f:
            lines = f.readlines()
        params = {}
        for line in lines:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            if '=' in line:
                key, val = line.split('=', 1)
                params[key.strip()] = float(val.split('#')[0].strip())
        required = ['D', 'fmin', 'fmax']
        if not all(p in params for p in required):
            print("Отсутствуют параметры")
            return None, None, None
        return params['D'], params['fmin'], params['fmax']
    except Exception as e:
        print(f"Ошибка: {e}")
        return None, None, None

def main():
    print("Расчет ЭПР идеально проводящей сферы")
    print("=" * 50)
    diameter, f_min, f_max = read_parameters_from_file('task_rcs_01.txt')
    if diameter is None:
        print("Не удалось прочитать параметры")
        return
    if f_min >= f_max or diameter <= 0:
        print("Ошибка в параметрах")
        return
    calculator = RCSCalculator(diameter)
    frequencies = np.logspace(np.log10(f_min), np.log10(f_max), 200)
    wavelengths = 3e8 / frequencies
    rcs_values = [calculator.calculate_rcs(f) for f in frequencies]
    
    root = ET.Element("data")
    for f, w, r in zip(frequencies, wavelengths, rcs_values):
        row = ET.SubElement(root, "row")
        ET.SubElement(row, "freq").text = f"{f:.6e}"
        ET.SubElement(row, "lambda").text = f"{w:.6e}"
        ET.SubElement(row, "rcs").text = f"{r:.6e}"
    ET.ElementTree(root).write('result_rcs.xml', encoding='utf-8', xml_declaration=True)
    
    plt.figure(figsize=(12, 7))
    plt.loglog(frequencies, rcs_values, 'b-', linewidth=2)
    plt.xlabel('Частота, Гц')
    plt.ylabel('ЭПР, м²')
    plt.title(f'ЭПР идеально проводящей сферы (D = {diameter} м)')
    plt.grid(True, which="both", ls="-", alpha=0.3)
    plt.tight_layout()
    plt.savefig('rcs_plot.png', dpi=300)
    plt.show()
    
    print("Результаты сохранены в result_rcs.xml и rcs_plot.png")

if __name__ == "__main__":
    main()
