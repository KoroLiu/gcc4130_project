# fix_chinese_font.py
"""
为所有可视化模块添加中文字体支持
"""

font_config = '''
# 中文字体配置
import matplotlib
import platform

def setup_chinese_font():
    """配置matplotlib中文显示"""
    system = platform.system()
    
    if system == 'Linux':
        fonts = ['WenQuanYi Micro Hei', 'WenQuanYi Zen Hei', 'Noto Sans CJK SC', 'DejaVu Sans']
    elif system == 'Darwin':
        fonts = ['PingFang SC', 'Heiti SC', 'STHeiti']
    else:
        fonts = ['SimHei', 'Microsoft YaHei', 'KaiTi']
    
    for font in fonts:
        try:
            matplotlib.rcParams['font.sans-serif'] = [font]
            matplotlib.rcParams['axes.unicode_minus'] = False
            print(f"✓ 中文字体设置为: {font}")
            return True
        except:
            continue
    
    print("⚠ 警告: 未找到中文字体，可能显示为方框")
    matplotlib.rcParams['axes.unicode_minus'] = False
    return False

# 设置字体
setup_chinese_font()
'''

# 需要修改的文件
files_to_fix = [
    'src/visualizer.py',
    'src/feature_analyzer.py'
]

for filepath in files_to_fix:
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # 检查是否已经添加过
        if 'setup_chinese_font' in content:
            print(f"✓ {filepath} 已经配置过中文字体")
            continue
        
        # 在导入语句后添加字体配置
        import_end = content.find('\n\nclass') if '\n\nclass' in content else content.find('\n\ndef')
        
        if import_end > 0:
            new_content = content[:import_end] + '\n' + font_config + '\n' + content[import_end:]
            
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(new_content)
            
            print(f"✓ {filepath} 已添加中文字体配置")
        else:
            print(f"⚠ {filepath} 结构异常，请手动添加")
            
    except Exception as e:
        print(f"✗ {filepath} 处理失败: {e}")

print("\n完成！请重新运行: python main.py")