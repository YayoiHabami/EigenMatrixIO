"""
ベクトル・行列のバイナリ入出力モジュール
C++側（std::vector, Eigen::Matrix）と、Python側（numpy.ndarray）で
データをやり取りするための関数群を提供する。

Classes
-------
TypeInfo
    C++側のTypeInfo構造体を模したヘルパークラス
    1つのベクトル/行列の型情報を保持する

Functions
---------
save_vector(filename: str, vec: np.ndarray)
    1次元numpy配列をバイナリファイルとして保存する (C++のSaveVectorAsBinary互換)
load_vector(filename: str) -> np.ndarray
    バイナリファイルから1次元numpy配列を読み込む (C++のLoadVectorFromBinary互換)
save_matrix(filename: str, mat: np.ndarray)
    2次元numpy配列をバイナリファイルとして保存する (C++のSaveMatrixAsBinary互換)
load_matrix(filename: str) -> np.ndarray
    バイナリファイルから2次元numpy配列を読み込む (C++のLoadMatrixFromBinary互換)
save_matrices(filename: str, mats: list[np.ndarray])
    複数の同じ形式の行列をバイナリファイルに連続して保存する (C++のSaveMatricesAsBinary互換)
load_matrices(filename: str) -> list[np.ndarray]
    バイナリファイルから複数の行列を連続して読み込む (C++のLoadMatricesFromBinary互換)
"""
import struct
import os
from time import perf_counter

import numpy as np



class TypeInfo:
    """C++側のTypeInfo構造体を模したヘルパークラス"""
    def __init__(self, dtype):
        self.dtype = np.dtype(dtype)
        self.byte_size = self.dtype.itemsize
        self.is_bool = (self.dtype.kind == 'b')
        self.is_floating_point = (self.dtype.kind == 'f')

        # C++のstd::is_signedは浮動小数点数でもtrueを返す
        if self.is_floating_point:
            self.is_signed = True
        elif self.dtype.kind in ('i', 'b'): # int or bool (bool is technically unsigned but check implementation logic)
            # C++実装では bool型の is_signed フラグは Encode() で ((is_signed ? 1 : 0) << 9) されるが、
            # AnalyzeArithmeticTypeでは std::is_signed_v<bool> は通常 false。
            # ただしTypeInfo::Encodeでは is_boolが立っていればデコード時に特別扱いされるため、
            # ここのis_signedは整数型の場合に重要。
            self.is_signed = (self.dtype.kind == 'i')
        else:
            self.is_signed = False

    def encode(self) -> int:
        """型情報をuint16にエンコードする"""
        code = (self.byte_size & 0x00FF)
        if self.is_floating_point:
            code |= (1 << 8)
        if self.is_signed:
            code |= (1 << 9)
        if self.is_bool:
            code |= (1 << 10)
        return code

def _dtype_from_type_info_code(code: int) -> np.dtype:
    """エンコードされたuint16からnumpyのdtypeを復元する

    Parameters
    ----------
    code : int
        エンコードされた型情報 (uint16)

    Returns
    -------
    np.dtype
        復元されたnumpyのdtype
    """
    byte_size = code & 0x00FF
    is_floating_point = (code & 0x0100) != 0
    is_signed = (code & 0x0200) != 0
    is_bool = (code & 0x0400) != 0

    if is_bool:
        # bool型は1バイトとして扱う（パッキングは読み込み側で処理）
        if byte_size != 1:
            raise ValueError(f"Unsupported bool size: {byte_size}")
        return np.dtype('bool')

    if is_floating_point:
        if byte_size == 4:
            return np.dtype('float32')
        elif byte_size == 8:
            return np.dtype('float64')
        else:
            raise ValueError(f"Unsupported floating point size: {byte_size}")

    if is_signed:
        if byte_size == 1:
            return np.dtype('int8')
        if byte_size == 2:
            return np.dtype('int16')
        if byte_size == 4:
            return np.dtype('int32')
        if byte_size == 8:
            return np.dtype('int64')
    else:
        if byte_size == 1:
            return np.dtype('uint8')
        if byte_size == 2:
            return np.dtype('uint16')
        if byte_size == 4:
            return np.dtype('uint32')
        if byte_size == 8:
            return np.dtype('uint64')

    raise ValueError(f"Unsupported type info code: {code} "
                     f"(size={byte_size}, float={is_floating_point}, signed={is_signed})")

def _encode_array_data(arr: np.ndarray) -> bytes:
    """配列データをバイナリ文字列(bytes)に変換する。
    TypeInfoとSizeヘッダを含む。

    Parameters
    ----------
    arr : np.ndarray
        エンコードする1次元numpy配列

    Returns
    -------
    bytes
        エンコードされたバイナリデータ
    """

    # 型情報の作成
    type_info = TypeInfo(arr.dtype)
    type_code = type_info.encode()

    # ヘッダ (TypeInfo: uint16, Size: uint64)
    # リトルエンディアン '<' を指定
    header = struct.pack('<HQ', type_code, arr.size)

    data_bytes = b''

    if type_info.is_bool:
        # bool型はビットパッキングを行う
        # C++実装: packed[i / 8] |= (1 << (7 - (i % 8)))
        # これはBig-endian bit order (上位ビットから埋める) に相当
        # numpy.packbits はデフォルトで 'big' なのでこれを使用
        packed = np.packbits(arr, bitorder='big')
        data_bytes = packed.tobytes()
    else:
        # 通常の数値型はバイト列をそのまま使用
        # C++側がmemcpyを使っているため、エンディアンに注意が必要だが、
        # 通常x86/x64系同士ならNumPyのデフォルト(リトルエンディアン)で適合する。
        # 明示的にリトルエンディアンに変換してtobytesする。
        if arr.dtype.byteorder == '>':
            arr = arr.astype(arr.dtype.newbyteorder('<'))
        data_bytes = arr.tobytes()

    return header + data_bytes

def _decode_array_data(data: bytes, offset: int = 0) -> tuple[np.ndarray, int]:
    """バイナリデータから配列を復元する。配列と読み込んだバイト数を返す。

    Parameters
    ----------
    data : bytes
        バイナリデータ
    offset : int, optional
        データの読み込み開始オフセット, by default 0

    Returns
    -------
    tuple[np.ndarray, int]
        復元されたnumpy配列と、読み込んだバイト数
    """

    # ヘッダ読み込み
    if len(data) < offset + 10: # 2 (uint16) + 8 (uint64)
        raise ValueError("Data too short for vector header")

    type_code = struct.unpack_from('<H', data, offset)[0]
    offset += 2

    vec_size = struct.unpack_from('<Q', data, offset)[0]
    offset += 8

    dtype = _dtype_from_type_info_code(type_code)

    if dtype == np.bool_:
        # bool型のデコード (ビットアンパッキング)
        packed_size = (vec_size + 7) // 8
        if len(data) < offset + packed_size:
            raise ValueError("Data too short for bool vector body")

        packed_bytes = data[offset : offset + packed_size]
        # numpyで読み込み
        packed_arr = np.frombuffer(packed_bytes, dtype=np.uint8)
        # アンパック (bitorder='big')
        unpacked = np.unpackbits(packed_arr, bitorder='big')
        # サイズを合わせてbool型に変換
        arr = unpacked[:vec_size].astype(bool)

        return arr, 10 + packed_size
    else:
        # 通常型のデコード
        element_size = dtype.itemsize
        total_bytes = vec_size * element_size

        if len(data) < offset + total_bytes:
            raise ValueError(f"Data too short for vector body. Expected {total_bytes}, got {len(data) - offset}")

        # frombufferは参照を返すので、安全のためnp.frombufferを使う。
        arr = np.frombuffer(data, dtype=dtype, count=vec_size, offset=offset)

        # 配列がリトルエンディアンであることを保証（C++互換）
        # システムがビッグエンディアンの場合は変換が必要だが、通常はそのまま使える
        return arr.copy(), 10 + total_bytes

def _encode_matrix_data(mat: np.ndarray) -> bytes:
    """行列データをバイナリ文字列(bytes)に変換する。
    TypeInfoとSizeヘッダを含む。

    Parameters
    ----------
    mat : np.ndarray
        エンコードする2次元numpy配列

    Returns
    -------
    bytes
        エンコードされたバイナリデータ
    """
    if mat.ndim != 2:
        raise ValueError("mat must be a 2-dimensional array")

    rows, cols = mat.shape

    # NumPyはデフォルトでRowMajor (C-style)。
    # C++(Eigen)はデフォルトでColumnMajor。
    # フラグに従って保存する。
    # F_CONTIGUOUS (ColumnMajor) なら is_column_major=True
    is_column_major = mat.flags['F_CONTIGUOUS']

    # データをフラットなバイト列にするための準備
    # is_column_majorなら、Fortran orderでフラット化すればメモリ並びと一致する
    # そうでないなら、C orderでフラット化
    order = 'F' if is_column_major else 'C'
    flat_data = mat.ravel(order=order)

    # 配列部分のエンコード
    vector_encoded = _encode_array_data(flat_data)

    # マトリックスヘッダの作成
    # Rows(u64), Cols(u64), IsColMajor(bool)
    # boolはC++では1バイト(bool)として書き込まれる (sizeof(bool)は通常1)
    matrix_header = struct.pack('<QQ?', rows, cols, is_column_major)

    return matrix_header + vector_encoded

def _decode_matrix_data(data: bytes, offset: int = 0) -> tuple[np.ndarray, int]:
    """バイナリデータから行列を復元する。行列と読み込んだバイト数を返す。

    Parameters
    ----------
    data : bytes
        バイナリデータ
    offset : int, optional
        データの読み込み開始オフセット, by default 0

    Returns
    -------
    tuple[np.ndarray, int]
        復元されたnumpy配列と、読み込んだバイト数

    Raises
    ------
    ValueError
        データ形式が不正な場合
    """
    if len(data) < 17: # 8(Rows) + 8(Cols) + 1(Bool)
        raise ValueError("Data too short for matrix header")

    rows = struct.unpack_from('<Q', data, offset)[0]
    offset += 8
    cols = struct.unpack_from('<Q', data, offset)[0]
    offset += 8
    is_column_major = struct.unpack_from('<?', data, offset)[0]
    offset += 1

    # データ部分（Vector形式）をデコード
    flat_arr, _ = _decode_array_data(data, offset)

    # 期待されるサイズチェック
    if flat_arr.size != rows * cols:
        raise ValueError(f"Matrix data size mismatch. Expected {rows*cols}, got {flat_arr.size}")

    # reshape
    # is_column_major=Trueなら、データはColumn-major順で並んでいるので、order='F'で読み込む
    order = 'F' if is_column_major else 'C'
    mat = flat_arr.reshape((rows, cols), order=order)

    return mat, 17 + flat_arr.nbytes

# ==========================================
# 公開API
# ==========================================

def save_vector(filename: str, vec: np.ndarray):
    """
    1次元numpy配列をバイナリファイルとして保存する (C++のSaveVectorAsBinary互換)

    Parameters
    ----------
    filename : str
        保存先のファイル名
    vec : np.ndarray
        保存する1次元numpy配列

    Raises
    ------
    ValueError
        vecが1次元配列でない場合
    """
    if vec.ndim != 1:
        # 1次元でない場合は安全のためエラーを投げる
        # ユーザーが意図的にravel()して渡すことを期待。
        raise ValueError("vec must be a 1-dimensional array")

    encoded_data = _encode_array_data(vec)

    with open(filename, 'wb') as f:
        f.write(encoded_data)

def load_vector(filename: str) -> np.ndarray:
    """
    バイナリファイルから1次元numpy配列を読み込む (C++のLoadVectorFromBinary互換)

    Parameters
    ----------
    filename : str
        読み込むファイル名

    Returns
    -------
    np.ndarray
        読み込まれた1次元numpy配列

    Raises
    ------
    FileNotFoundError
        指定されたファイルが存在しない場合
    """
    if not os.path.exists(filename):
        raise FileNotFoundError(f"File not found: {filename}")

    with open(filename, 'rb') as f:
        data = f.read()

    arr, _ = _decode_array_data(data)
    return arr

def save_matrix(filename: str, mat: np.ndarray):
    """
    2次元numpy配列をバイナリファイルとして保存する (C++のSaveMatrixAsBinary互換)

    Parameters
    ----------
    filename : str
        保存先のファイル名
    mat : np.ndarray
        保存する2次元numpy配列

    Raises
    ------
    ValueError
        matが2次元配列でない場合
    """
    matrix_encoded = _encode_matrix_data(mat)

    with open(filename, 'wb') as f:
        f.write(matrix_encoded)

def load_matrix(filename: str) -> np.ndarray:
    """
    バイナリファイルから2次元numpy配列を読み込む (C++のLoadMatrixFromBinary互換)

    Parameters
    ----------
    filename : str
        読み込むファイル名

    Returns
    -------
    np.ndarray
        読み込まれた2次元numpy配列

    Raises
    ------
    FileNotFoundError
        指定されたファイルが存在しない場合
    ValueError
        ファイル形式が不正な場合
    """
    if not os.path.exists(filename):
        raise FileNotFoundError(f"File not found: {filename}")

    with open(filename, 'rb') as f:
        data = f.read()

    mat, _ = _decode_matrix_data(data)
    return mat

def save_matrices(filename: str, mats: list[np.ndarray]):
    """
    複数の同じ形式の行列をバイナリファイルに連続して保存する (C++のSaveMatricesAsBinary互換)

    Parameters
    ----------
    filename : str
        出力先のファイル名
    mats : list[np.ndarray]
        出力対象の行列群 (すべて2次元配列であること)

    Raises
    ------
    ValueError
        行列が2次元でない場合
    """
    with open(filename, 'wb') as f:
        # 行列数を先頭に記録
        num_matrices = len(mats)
        f.write(struct.pack('<Q', num_matrices))

        for mat in mats:
            if mat.ndim != 2:
                raise ValueError("All matrices must be 2-dimensional")

            encoded_data = _encode_matrix_data(mat)
            data_size = len(encoded_data)

            # 行列データのサイズを記録
            f.write(struct.pack('<Q', data_size))
            # 行列データを記録
            f.write(encoded_data)

def load_matrices(filename: str) -> list[np.ndarray]:
    """
    バイナリファイルから複数の行列を連続して読み込む (C++のLoadMatricesFromBinary互換)

    Parameters
    ----------
    filename : str
        読み込み元のファイル名

    Returns
    -------
    list[np.ndarray]
        読み込んだ行列群

    Raises
    ------
    FileNotFoundError
        ファイルが存在しない場合
    ValueError
        ファイル形式が不正な場合
    """
    if not os.path.exists(filename):
        raise FileNotFoundError(f"File not found: {filename}")

    mats = []
    with open(filename, 'rb') as f:
        # 行列数を取得
        chunk = f.read(8)
        if len(chunk) < 8:
            # ファイルが空、あるいはヘッダ不足の場合は空リストを返す
            return []

        num_matrices = struct.unpack('<Q', chunk)[0]

        for _ in range(num_matrices):
            # 行列データのサイズを取得
            chunk = f.read(8)
            if len(chunk) < 8:
                raise ValueError("Unexpected end of file while reading matrix size")
            data_size = struct.unpack('<Q', chunk)[0]

            # 行列データを取得
            encoded_data = f.read(data_size)
            if len(encoded_data) < data_size:
                raise ValueError("Unexpected end of file while reading matrix data")

            # 行列データをデコードして格納
            mat, _ = _decode_matrix_data(encoded_data)
            mats.append(mat)


    return mats

def _main():
    """簡単なテストコード"""
    # Vector Test
    print("--- Vector Test ---")
    vec = np.array([1.1, 2.2, 3.3, 4.4], dtype=np.float32)
    save_vector("test_vec.bin", vec)
    loaded_vec = load_vector("test_vec.bin")
    print(f"Original: {vec}")
    print(f"Loaded:   {loaded_vec}")
    assert np.allclose(vec, loaded_vec)

    # Bool Vector Test
    print("\n--- Bool Vector Test ---")
    bool_vec = np.array([True, False, True, True, False], dtype=bool)
    save_vector("test_bool.bin", bool_vec)
    loaded_bool = load_vector("test_bool.bin")
    print(f"Original: {bool_vec}")
    print(f"Loaded:   {loaded_bool}")
    assert np.array_equal(bool_vec, loaded_bool)

    # Matrix Test
    print("\n--- Matrix Test ---")
    mat = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.int32) # (2, 3)
    save_matrix("test_mat.bin", mat)
    loaded_mat = load_matrix("test_mat.bin")
    print(f"Original shape: {mat.shape}")
    print(f"Loaded shape:   {loaded_mat.shape}")
    print(f"Loaded data:\n{loaded_mat}")
    assert np.array_equal(mat, loaded_mat)

    # From C++
    data_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(data_dir, "..", "tests", "data")

    # bool vector: true, false, true, true, false, false, true, true, true, true, false
    print("\n--- Load Vector from C++ Test ---")
    start_time = perf_counter()
    loaded_bool_vec = load_vector(os.path.join(data_dir, "bool_vector.bin"))
    print(f"Loaded bool vector from C++: {loaded_bool_vec}")
    expected_bool_vec = np.array([True, False, True, True, False, False,
                                 True, True, True, True, False], dtype=bool)
    assert np.array_equal(loaded_bool_vec, expected_bool_vec)

    # float vector: {1.0, 2.0, 3.0, 4.0, 5.0}
    loaded_float_vec = load_vector(os.path.join(data_dir, "float_vector.bin"))
    print(f"Loaded float vector from C++: {loaded_float_vec}")
    expected_float_vec = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32)
    assert np.allclose(loaded_float_vec, expected_float_vec)

    # matrix: 3x1000000
    loaded_mat = load_matrix(os.path.join(data_dir, "large_matrix.bin"))
    print(f"Loaded matrix shape from C++: {loaded_mat.shape}")
    assert loaded_mat.shape == (3, 1000000)
    print(f"Time taken to load large matrix: {perf_counter() - start_time:.4f} seconds")

    # matrices: 3x2028900, 3x423, 3x8123, 3x26808
    print("\n--- Load Matrices from C++ Test ---")
    start_time = perf_counter()
    loaded_mats = load_matrices(os.path.join(data_dir, "matrices.bin"))
    expected_shapes = [(3, 2028900), (3, 423), (3, 8123), (3, 26808)]
    for i, mat in enumerate(loaded_mats):
        print(f"Matrix {i} shape: {mat.shape}, expected: {expected_shapes[i]}")
        assert mat.shape == expected_shapes[i]
    print(f"Time taken to load matrices: {perf_counter() - start_time:.4f} seconds")

    # Clean up
    if os.path.exists("test_vec.bin"):
        os.remove("test_vec.bin")
    if os.path.exists("test_bool.bin"):
        os.remove("test_bool.bin")
    if os.path.exists("test_mat.bin"):
        os.remove("test_mat.bin")
    print("\nAll tests passed.")

if __name__ == "__main__":
    _main()
