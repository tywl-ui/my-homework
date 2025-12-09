#!/usr/bin/env python3
"""
项目结构验证脚本
验证联邦学习项目的完整性和正确性
"""

import os
import sys
from pathlib import Path
from typing import List, Dict, Tuple

def check_directory_structure(project_root: Path) -> Tuple[bool, List[str]]:
    """检查目录结构"""
    print("🔍 检查目录结构...")
    
    required_dirs = [
        'src', 'config', 'scripts', 'models', 'logs', 
        'results', 'web'
    ]
    
    missing_dirs = []
    for dir_name in required_dirs:
        dir_path = project_root / dir_name
        if not (dir_path.exists() and dir_path.is_dir()):
            missing_dirs.append(dir_name)
    
    if missing_dirs:
        print(f"❌ 缺失目录: {missing_dirs}")
        return False, missing_dirs
    else:
        print("✅ 所有必需目录都存在")
        return True, []

def check_core_files(project_root: Path) -> Tuple[bool, List[str]]:
    """检查核心文件"""
    print("📄 检查核心文件...")
    
    required_files = [
        'src/federated/server.py',
        'src/federated/client.py', 
        'src/models/simple_net.py',
        'src/utils/validation.py',
        'src/utils/centralized_inferences.py',
        'src/utils/data_preparation.py',
        'src/pipelines/centralized_inference_pipeline.py',
        'src/pipelines/data_pipeline.py',
        'config/federated_config.py',
        'config/logging_config.py',
        'config/__init__.py',
        'requirements.txt',
        'README_STRUCTURE.md'
    ]
    
    missing_files = []
    for file_path in required_files:
        file_obj = project_root / file_path
        if not (file_obj.exists() and file_obj.is_file()):
            missing_files.append(file_path)
    
    if missing_files:
        print(f"❌ 缺失文件: {missing_files}")
        return False, missing_files
    else:
        print("✅ 所有核心文件都存在")
        return True, []

def check_imports(project_root: Path) -> Tuple[bool, List[str]]:
    """检查导入路径"""
    print("🔄 检查导入路径...")
    
    sys.path.append(str(project_root))
    
    modules_to_check = [
        'src.federated.server',
        'src.federated.client',
        'src.models.simple_net',
        'src.utils.validation',
        'src.utils.centralized_inferences',
        'src.utils.data_preparation',
        'src.pipelines.centralized_inference_pipeline',
        'src.pipelines.data_pipeline',
        'config.federated_config',
        'config.logging_config'
    ]
    
    failed_imports = []
    for module_name in modules_to_check:
        try:
            __import__(module_name)
            print(f"✅ {module_name} 导入成功")
        except Exception as e:
            print(f"❌ {module_name} 导入失败: {e}")
            failed_imports.append(module_name)
    
    if failed_imports:
        return False, failed_imports
    else:
        print("✅ 所有模块导入都成功")
        return True, []

def check_config_files(project_root: Path) -> Tuple[bool, List[str]]:
    """检查配置文件"""
    print("⚙️  检查配置文件...")
    
    try:
        from config.federated_config import FederatedConfig, DEFAULT_CONFIG
        from config.logging_config import setup_logging
        
        # 测试默认配置
        config = DEFAULT_CONFIG
        print(f"✅ 默认配置加载成功: {config.model_type}")
        
        # 测试日志配置
        logger = setup_logging("DEBUG", name="test")
        logger.info("测试日志配置")
        print("✅ 日志配置成功")
        
        return True, []
    except Exception as e:
        print(f"❌ 配置检查失败: {e}")
        return False, [str(e)]

def generate_report(
    dir_check: bool, 
    file_check: bool, 
    import_check: bool, 
    config_check: bool,
    all_missing: Dict[str, List[str]]
) -> None:
    """生成验证报告"""
    print("\n" + "="*60)
    print("📋 项目结构验证报告")
    print("="*60)
    
    checks = [
        ("目录结构", dir_check),
        ("核心文件", file_check),
        ("导入路径", import_check),
        ("配置文件", config_check)
    ]
    
    passed = sum(1 for _, result in checks if result)
    total = len(checks)
    
    print(f"总体状态: {passed}/{total} 项检查通过")
    
    for check_name, result in checks:
        status = "✅ 通过" if result else "❌ 失败"
        print(f"  {check_name}: {status}")
    
    if any(not result for _, result in checks):
        print("\n🔧 需要修复的问题:")
        for check_name, missing_items in all_missing.items():
            if missing_items:
                print(f"  {check_name}: {missing_items}")
    
    if passed == total:
        print("\n🎉 恭喜！项目结构验证完全通过！")
        print("项目已准备好进行联邦学习实验。")
    else:
        print(f"\n⚠️  项目结构存在 {total - passed} 个问题需要修复")
    
    print("="*60)

def main():
    """主函数"""
    print("🚀 开始联邦学习项目结构验证...")
    print("="*60)
    
    project_root = Path('.')
    
    # 执行各项检查
    dir_ok, missing_dirs = check_directory_structure(project_root)
    file_ok, missing_files = check_core_files(project_root)
    import_ok, failed_imports = check_imports(project_root)
    config_ok, config_errors = check_config_files(project_root)
    
    # 收集所有缺失项
    all_missing = {
        "目录": missing_dirs,
        "文件": missing_files,
        "导入": failed_imports,
        "配置": config_errors
    }
    
    # 生成报告
    generate_report(dir_ok, file_ok, import_ok, config_ok, all_missing)
    
    # 返回退出码
    return 0 if all([dir_ok, file_ok, import_ok, config_ok]) else 1

if __name__ == "__main__":
    sys.exit(main())