import math
import numpy as np
import xml.etree.ElementTree as ET
from xml.dom import minidom
import matplotlib.pyplot as plt
import os

class RCSCalculator: #класс для расчета ЭПР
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
                
                if abs(jn) > 1e-10 and abs(hn1_deriv) > 1e-10:
                    an = (kr * jn_deriv) / (kr * hn1_deriv)
                else:
                    an = 0
                
                if abs(jn_deriv) > 1e-10 and abs(hn1) > 1e-10:
                    bn = (kr * jn) / (kr * hn1)
                else:
                    bn = 0
                
                term = ((-1) ** n) * (2*n + 1) * (bn - an)
                sigma += term
                
                if n > 3 and abs(term) < 1e-6 * abs(sigma):
                    break
                    
            except (OverflowError, ZeroDivisionError):
                break
        
        rcs = (wavelength ** 2 / math.pi) * abs(sigma) ** 2
        return max(rcs, 1e-20) 

class ResultWriter:
    
    @staticmethod
    def write_xml_format5(frequencies, wavelengths, rcs_values, filename):
        root = ET.Element("data")
        
        for i, (freq, lam, rcs) in enumerate(zip(frequencies, wavelengths, rcs_values)):
            row = ET.SubElement(root, "row")
            
            freq_elem = ET.SubElement(row, "freq")
            freq_elem.text = f"{freq:.6e}"
            
            lambda_elem = ET.SubElement(row, "lambda")
            lambda_elem.text = f"{lam:.6e}"
            
            rcs_elem = ET.SubElement(row, "rcs")
            rcs_elem.text = f"{rcs:.6e}"
        
        xml_str = '<?xml version="1.0" encoding="UTF-8"?>\n'
        xml_str += ET.tostring(root, encoding='unicode')
        
        with open(filename, 'w', encoding='utf-8') as f:
            f.write(xml_str)

def read_parameters_from_file(filename):
    print(f"Чтение параметров из файла: {filename}")
    
    if not os.path.exists(filename):
        print(f"Файл {filename} не найден!")
        return None, None, None
    
    try:
        with open(filename, 'r', encoding='utf-8') as f:
            content = f.read().strip()
            print(f"Содержимое файла:\n{content}")
            print("-" * 50)
            
            lines = content.split('\n')
            params = {}
            
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                
                if '=' in line:
                    key, value = line.split('=', 1)
                    key = key.strip()
                    value = value.strip()
                elif ':' in line:
                    key, value = line.split(':', 1)
                    key = key.strip()
                    value = value.strip()
                elif '\t' in line:
                    parts = line.split('\t')
                    if len(parts) >= 2:
                        key, value = parts[0], parts[1]
                    else:
                        continue
                else:
                    parts = line.split()
                    if len(parts) >= 3:
                        params['D'] = float(parts[0])
                        params['fmin'] = float(parts[1])
                        params['fmax'] = float(parts[2])
                    continue
                
                try:
                    if '#' in value:
                        value = value.split('#')[0].strip()
                    if '//' in value:
                        value = value.split('//')[0].strip()
                    
                    params[key] = float(value)
                except ValueError as e:
                    print(f"Ошибка преобразования значения '{value}' для ключа '{key}': {e}")
                    continue

            required_params = ['D', 'fmin', 'fmax']
            missing_params = [p for p in required_params if p not in params]
            
            if missing_params:
                print(f"Отсутствуют параметры: {missing_params}")
                return None, None, None
            
            diameter = params['D']
            f_min = params['fmin']
            f_max = params['fmax']
            
            print("Успешно прочитаны параметры:")
            print(f"  Диаметр сферы (D): {diameter} м")
            print(f"  Минимальная частота (fmin): {f_min:.2e} Гц")
            print(f"  Максимальная частота (fmax): {f_max:.2e} Гц")
            
            return diameter, f_min, f_max
            
    except Exception as e:
        print(f"Ошибка при чтении файла {filename}: {e}")
        return None, None, None

    with open('task_rcs_01.txt', 'w', encoding='utf-8') as f:
        f.write(sample_content)
    print("Создан примерный файл task_rcs_01.txt")

def main():
    print("Расчет ЭПР идеально проводящей сферы")
    print("=" * 60)
    
    input_filename = 'task_rcs_01.txt'
    diameter, f_min, f_max = read_parameters_from_file(input_filename)

    if diameter is None:
        print(f"\nНе удалось прочитать параметры из файла {input_filename}")
        create_sample_parameters_file()
        print("Пожалуйста, проверьте файл и запустите программу снова.")
        return

    if f_min >= f_max:
        print("Ошибка: fmin должен быть меньше fmax!")
        return
    
    if diameter <= 0:
        print("Ошибка: диаметр должен быть положительным числом!")
        return
    
    print(f"\nПараметры расчета:")
    print(f"  Диаметр сферы: {diameter} м")
    print(f"  Радиус сферы: {diameter/2:.3f} м")
    print(f"  Диапазон частот: {f_min:.2e} - {f_max:.2e} Гц")
    print(f"  Диапазон длин волн: {3e8/f_max:.2e} - {3e8/f_min:.2e} м")

    calculator = RCSCalculator(diameter)
    
    num_points = 200
    frequencies = np.logspace(np.log10(f_min), np.log10(f_max), num_points)
    wavelengths = 3e8 / frequencies
    rcs_values = []

    print(f"\nРасчет ЭПР для {num_points} точек...")
    for i, freq in enumerate(frequencies):
        rcs = calculator.calculate_rcs(freq)
        rcs_values.append(rcs)
        
        if (i + 1) % 40 == 0 or (i + 1) == num_points:
            progress = ((i + 1) / num_points) * 100
            print(f"  Прогресс: {i+1}/{num_points} точек ({progress:.1f}%)")
    
    # класс для выводов результата
    writer = ResultWriter()
    output_filename = 'result_rcs.xml'
    writer.write_xml_format5(frequencies, wavelengths, rcs_values, output_filename)
    
    print(f"\nРезультаты сохранены в файл: {output_filename}")
    
    print("\nПервые 5 строк результата:")
    try:
        with open(output_filename, 'r', encoding='utf-8') as f:
            lines = f.readlines()[:8]
            for i, line in enumerate(lines):
                if i < 7:
                    print(f"  {line.rstrip()}")
                elif i == 7:
                    print("  ...")
    except Exception as e:
        print(f"Ошибка при чтении результата: {e}")

    print("\nПостроение графика")
    try:
        plt.figure(figsize=(12, 7))
        plt.loglog(frequencies, rcs_values, 'b-', linewidth=2, label='ЭПР сферы')
        plt.xlabel('Частота, Гц', fontsize=12)
        plt.ylabel('ЭПР, м²', fontsize=12)
        plt.title(f'ЭПР идеально проводящей сферы (D = {diameter} м)', fontsize=14)
        plt.grid(True, which="both", ls="-", alpha=0.3)
        plt.legend()
        plt.tight_layout()
        
        plot_filename = 'rcs_plot.png'
        plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
        print(f"График сохранен как: {plot_filename}")
        plt.show()
        
    except Exception as e:
        print(f"Ошибка при построении графика: {e}")
        print("График не будет построен, но расчет завершен успешно.")
    
    print("\nРасчет завершен!")

if __name__ == "__main__":
    main()