# EigenMatrixIO

**EigenMatrixIO**は、C++の`std::vector`や`Eigen::Matrix`を高速かつ安全にバイナリ形式で保存・読み込みするためのヘッダーオンリーライブラリです。付属のPythonモジュールを使用することで、C++で扱うEigenのデータ構造とPythonのNumPy配列との間で、シームレスなデータ交換が可能になります。

## 主な特徴

- **クロスランゲージ対応**: C++ (Eigen) とPython (NumPy) の間で、型を保持したままデータを相互に受け渡しできます。
- **型安全性**: バイナリファイルのヘッダーに型情報が埋め込まれており、読み込み時に型の不一致を自動検出します。
- **幅広い対応データ型**:
    - `std::vector<T>` (算術型および`bool`型に対応)
    - `Eigen::Matrix<T, N, M>` (Dense行列)
    - 複数の行列を1つのファイルに連続して保存・読み込み可能
- **導入が簡単**: C++側はヘッダーオンリーライブラリなので、インクルードパスに追加するだけで使用できます。

## 動作環境

### C++

- C++17以上
- [Eigen3](https://eigen.tuxfamily.org/)ライブラリ

### Python

- Python 3.9以上
- NumPy

## インストール方法

### C++での利用

本ライブラリはヘッダーオンリーライブラリです。以下の手順で導入できます：

1. `src/`ディレクトリ内のファイルをプロジェクトのインクルードパスに追加
2. `src/file_io.h`をインクルード

または、`string_io.h`と`file_io.h`をプロジェクトにコピーしても構いません。これだけで基本的な機能がすべて利用可能になります。

**Eigenライブラリの導入**:

- Eigenは本ライブラリの依存関係です。まだ導入していない場合は、[Eigenの公式サイト](https://eigen.tuxfamily.org/dox/GettingStarted.html)を参照してインストールしてください。
- CMakeを使用している場合、`FetchContent`を利用してEigenを自動的に取得することも可能です。`example/CMakeLists.txt`を参考にしてください。

### Pythonでの利用

`py_src/file_io.py`をプロジェクトにコピーするか、Pythonのモジュール検索パスが通る場所に配置してください。

## 使用方法

### C++での使用例

名前空間`eigen_io`内の関数を使用します。

#### std::vectorの保存と読み込み

```cpp
#include <iostream>
#include <vector>
#include <Eigen/Dense>
#include "src/file_io.h"

int main() {
    // --- std::vector の保存・読み込み ---
    std::vector<float> vec = {1.0f, 2.0f, 3.0f};

    // バイナリファイルに保存
    eigen_io::SaveVectorAsBinary("vector.bin", vec);

    // バイナリファイルから読み込み
    try {
        auto loaded_vec = eigen_io::LoadVectorFromBinary<float>("vector.bin");
        // loaded_vec の内容: {1.0, 2.0, 3.0}
    } catch (const std::exception& e) {
        std::cerr << "エラー: " << e.what() << std::endl;
    }

    return 0;
}
```

#### Eigen::Matrixの保存と読み込み

```cpp
int main() {
    // --- Eigen::Matrix の保存・読み込み ---
    Eigen::MatrixXd mat(2, 3);
    mat << 1, 2, 3,
           4, 5, 6;

    // バイナリファイルに保存
    eigen_io::SaveMatrixAsBinary("matrix.bin", mat);

    try {
        // 固定サイズで読み込み
        // ファイルに保存された行列のサイズと一致していれば、
        // 動的サイズ・固定サイズどちらの行列型でも読み込み可能
        auto loaded_mat = eigen_io::LoadMatrixFromBinary<double, 2, 3>("matrix.bin");

        // 動的サイズで読み込み
        // サイズを指定しない場合、動的サイズの行列として読み込まれます
        auto dynamic_mat = eigen_io::LoadMatrixFromBinary<double>("matrix.bin");

        // 半動的サイズで読み込み
        // 行または列のいずれか一方のみを動的サイズとして指定することも可能
        auto semi_dynamic_mat = 
                eigen_io::LoadMatrixFromBinary<double, 2, Eigen::Dynamic>("matrix.bin");
    } catch (const std::exception& e) {
        std::cerr << "エラー: " << e.what() << std::endl;
    }

    return 0;
}
```

### Pythonでの使用例

`file_io.py`モジュールを使用することで、C++で作成したバイナリファイルの読み込みや、C++向けのバイナリファイル書き出しが可能です。

```python
import numpy as np
from file_io import save_vector, load_vector, save_matrix, load_matrix

# --- ベクトルの保存・読み込み ---
# C++で読み込める形式で保存
vec = np.array([1.1, 2.2, 3.3], dtype=np.float32)
save_vector("vector_from_py.bin", vec)

# C++で保存されたファイルを読み込み
loaded_vec = load_vector("vector.bin")
print(loaded_vec)

# --- 行列の保存・読み込み ---
# C++で読み込める形式で保存
mat = np.array([[1, 2], [3, 4]], dtype=np.float64)
save_matrix("matrix_from_py.bin", mat)

# C++で保存されたファイルを読み込み
loaded_mat = load_matrix("matrix.bin")
print(loaded_mat)
print(f"形状: {loaded_mat.shape}")
```

## バイナリファイルフォーマット仕様

本ライブラリが使用するバイナリファイルは、以下の形式で構成されています。バイト順序はリトルエンディアンです。

### ベクトル / 配列形式

| フィールド | サイズ | 説明 |
| :--- | :--- | :--- |
| Type Info | 2バイト | データ型識別子 |
| Size | 8バイト | 要素数（符号なし64ビット整数） |
| Data | 可変 | データ本体（各要素が連続して格納） |

### 行列形式

| フィールド | サイズ | 説明 |
| :--- | :--- | :--- |
| Rows | 8バイト | 行数（符号なし64ビット整数） |
| Cols | 8バイト | 列数（符号なし64ビット整数） |
| Is Col Major | 1バイト | 列優先フラグ（Eigenの標準である列優先の場合は1） |
| Type Info | 2バイト | データ型識別子 |
| Size | 8バイト | 全要素数（Rows × Cols） |
| Data | 可変 | データ本体（格納順序はIs Col Majorフラグに従う） |

> **Type Info**: `Data`に格納される数値の型を、16ビット符号なし整数として表現します。C++、Pythonのどちらの環境でも`TypeInfo`構造体/クラスとして定義されます。
>
> - **ビット構成** (下位ビットから上位ビットへ):
>     - Bits 0-7 (8 bits): `byte_size` - データ型のバイトサイズ
>     - Bit 8 (1 bit): `is_floating_point` - 浮動小数点型かどうか (1=true, 0=false)
>     - Bit 9 (1 bit): `is_signed` - 符号付き型かどうか (1=true, 0=false)
>     - Bit 10 (1 bit): `is_bool` - bool型かどうか (1=true, 0=false)
>     - Bits 11-15 (5 bits): パディング (常に0)

## ライセンス

このライブラリはMITライセンスの下で公開されています。詳細については、[LICENSE](LICENSE)ファイルをご参照ください。

&copy; 2025 Yayoi Habami

