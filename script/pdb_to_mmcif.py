import sys
import argparse
import gemmi

def convert_pdb_to_mmcif(input_pdb: str, output_cif: str):
    """
    读取 PDB 文件并保存为 mmCIF 格式。
    """
    try:
        # 读取 PDB 文件
        structure = gemmi.read_pdb(input_pdb)
        
        # 设置结构名称（避免空名称警告）
        if structure.name == "":
            structure.name = input_pdb.split('/')[-1].replace('.pdb', '')
        
        # 方法1：使用 make_mmcif_document() + write_file()
        doc = structure.make_mmcif_document()
        doc.write_file(output_cif)
        
        # 如果上述方法不可用，可尝试备选方案：
        # gemmi.mmcif.write_structure(structure, output_cif)  # 需要 import gemmi.mmcif
        # 或 structure.write_minimal_cif(output_cif)  # 仅写入最小信息
        
        print(f"成功转换: {input_pdb} -> {output_cif}")
    except Exception as e:
        print(f"转换失败: {e}", file=sys.stderr)
        sys.exit(1)

def main():
    parser = argparse.ArgumentParser(
        description="将 PDB 文件转换为 mmCIF 格式",
        epilog="示例: pdb_to_mmcif.py input.pdb output.cif"
    )
    parser.add_argument("input", help="输入的 PDB 文件路径")
    parser.add_argument("output", help="输出的 mmCIF 文件路径")
    args = parser.parse_args()
    
    convert_pdb_to_mmcif(args.input, args.output)

if __name__ == "__main__":
    main()
