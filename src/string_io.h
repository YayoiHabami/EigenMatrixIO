/**
 * @file string_io.h
 * @brief バイナリ文字列への出力、バイナリ文字列からの変換を行う関数群
 * @author Yayoi Habami
 * @date 2025-12-02
 * @copyright 2025 Yayoi Habami
 */
#pragma once

#include <algorithm>
#include <string>
#include <type_traits>
#include <vector>

#include <Eigen/Core>

namespace eigen_io {

/// @brief 数値の型を表す構造体
struct TypeInfo {
    /// @brief バイト数
    /// @note bool型は基本的に1byte以上になるため、is_boolメンバで判定すること
    uint8_t byte_size;
    /// @brief 浮動小数点か
    bool is_floating_point;
    /// @brief 符号付きか
    bool is_signed;
    /// @brief bool型か
    bool is_bool;

    /// @brief otherをthisに変換できるか
    /// @param other 比較対象の型情報
    /// @return otherをthisに変換できる場合true
    bool IsConvertibleFrom(const TypeInfo& other) const {
        // bool型へはbool型以外からの変換は不可
        if (is_bool) {
            return other.is_bool;
        }
        // 浮動小数点から整数への変換は不可
        if (other.is_floating_point && !is_floating_point) {
            return false;
        }
        // 符号付きから符号無しへの変換は不可
        if (other.is_signed && !is_signed) {
            return false;
        }
        // バイト数が小さい型から大きい型への変換は不可
        if (other.byte_size > byte_size) {
            return false;
        }
        return true;
    }

    /// @brief uint16_tに変換する
    /// @return 変換後のuint16_t値
    /// @note このクラスのデータをuint16_tに変換する. ビット割り当ては次の通り：
    ///       <padding: 5bits><is_bool:1bit><is_signed:1bit>
    ///       <is_floating_point:1bit><byte_size:8bits>.
    ///       padding部分は0で埋める.
    uint16_t Encode() const {
        return (static_cast<uint16_t>(byte_size) & 0x00FF) |
               ((is_floating_point ? 1 : 0) << 8) |
               ((is_signed ? 1 : 0) << 9) |
               ((is_bool ? 1 : 0) << 10);
    }
    /// @brief uint16_tから復元する
    /// @param code Encode関数で生成されたコード
    void Decode(uint16_t code) {
        byte_size = static_cast<uint8_t>(code & 0x00FF);
        is_floating_point = (code & 0x0100) != 0;
        is_signed = (code & 0x0200) != 0;
        is_bool = (code & 0x0400) != 0;
    }
    /// @brief 2つのcharから復元する
    /// @param upper 上位8bit
    /// @param lower 下位8bit
    void Decode(const char upper, const char lower) {
        uint16_t code = (static_cast<uint8_t>(upper) << 8)
                      | static_cast<uint8_t>(lower);
        Decode(code);
    }
};

/// @brief 型情報を取得するテンプレート関数
/// @tparam T 解析対象の型
/// @return 解析結果の型情報
template<typename T>
std::enable_if_t<std::is_arithmetic_v<T>, TypeInfo>
AnalyzeArithmeticType() {
    TypeInfo info;

    // 基本的な型情報を取得
    info.byte_size = sizeof(T);
    info.is_floating_point = std::is_floating_point_v<T>;
    info.is_signed = std::is_signed_v<T>;

    // bool型か
    // const等を取り除くためにstd::remove_cv_tを使用
    info.is_bool = std::is_same_v<std::remove_cv_t<T>, bool>;

    return info;
}

/// @brief 指定された型情報に基づいてデータを読み込み、ターゲット型Tにキャストする
/// @tparam T キャスト先の型
/// @param data データのポインタ
/// @param info データの型情報
/// @return キャストされた値
template<typename T>
T ReadValueAndCast(const char* data, const TypeInfo& info) {
    if (info.is_bool) {
        // bool型はbyte_sizeが1であることを期待
        if (info.byte_size == 1) {
            uint8_t val;
            std::memcpy(&val, data, 1);
            return static_cast<T>(val != 0);
        }
        throw std::runtime_error("Unsupported bool size.");
    } else if (info.is_floating_point) {
        // 浮動小数点型
        if (info.byte_size == sizeof(float)) {
            float val;
            std::memcpy(&val, data, sizeof(float));
            return static_cast<T>(val);
        } else if (info.byte_size == sizeof(double)) {
            double val;
            std::memcpy(&val, data, sizeof(double));
            return static_cast<T>(val);
        }
    } else if (info.is_signed) {
        // 符号付き整数型
        switch (info.byte_size) {
            case 1: {
                int8_t val;
                std::memcpy(&val, data, 1);
                return static_cast<T>(val);
            }
            case 2: {
                int16_t val;
                std::memcpy(&val, data, 2);
                return static_cast<T>(val);
            }
            case 4: {
                int32_t val;
                std::memcpy(&val, data, 4);
                return static_cast<T>(val);
            }
            case 8: {
                int64_t val;
                std::memcpy(&val, data, 8);
                return static_cast<T>(val);
            }
        }
    } else {
        // 符号無し整数型
        switch (info.byte_size) {
            case 1: {
                uint8_t val;
                std::memcpy(&val, data, 1);
                return static_cast<T>(val);
            }
            case 2: {
                uint16_t val;
                std::memcpy(&val, data, 2);
                return static_cast<T>(val);
            }
            case 4: {
                uint32_t val;
                std::memcpy(&val, data, 4);
                return static_cast<T>(val);
            }
            case 8: {
                uint64_t val;
                std::memcpy(&val, data, 8);
                return static_cast<T>(val);
            }
        }
    }
    throw std::runtime_error("Unsupported data type or size.");
}

/**
 * 配列の出力 (入力はなし)
 */

/// @brief 配列をstringに変換する
/// @param arr 変換対象の配列
/// @param size 配列のサイズ
/// @return 変換後のstring
/// @note データの並びは以下の通り:
///      <type_info:2bytes><array_size:8bytes><data:...bytes>
template<typename T, typename = std::enable_if_t<std::is_arithmetic_v<T>>>
std::string EncodeArray(const T* arr, size_t size) {
    std::string result;

    // 型情報を取得してエンコード
    TypeInfo type_info = AnalyzeArithmeticType<T>();
    uint16_t type_code = type_info.Encode();

    // ベクトルのサイズをuint64_tで保持
    uint64_t arr_size = static_cast<uint64_t>(size);

    // 必要なサイズを予約 (型情報2byte + サイズ8byte + データサイズ)
    result.reserve(sizeof(type_code) + sizeof(arr_size) + size * sizeof(T));

    // bool型の場合は1bitパッキングを行うため特別扱い
    if constexpr (std::is_same_v<T, bool>) {
        // bool型の場合: 1bitパッキング
        size_t data_bytes = (size + 7) / 8;

        // 必要なサイズを予約 (型情報2byte + サイズ8byte + データサイズ)
        result.reserve(sizeof(type_code) + sizeof(arr_size) + data_bytes);

        // 型情報とサイズを追加
        result.append(reinterpret_cast<const char*>(&type_code), sizeof(type_code));
        result.append(reinterpret_cast<const char*>(&arr_size), sizeof(arr_size));
        // データを追加
        if (size > 0) {
            std::vector<uint8_t> packed(data_bytes, 0);
            for (size_t i = 0; i < size; ++i) {
                if (arr[i]) {
                    // 1bit目が最上位ビットになるようにシフト
                    packed[i / 8] |= (1 << (7 - (i % 8)));
                }
            }
            result.append(reinterpret_cast<const char*>(packed.data()), data_bytes);
        }
    } else {
        // 必要なサイズを予約 (型情報2byte + サイズ8byte + データサイズ)
        result.reserve(sizeof(type_code) + sizeof(arr_size) + size * sizeof(T));

        // 型情報とサイズを追加
        result.append(reinterpret_cast<const char*>(&type_code), sizeof(type_code));
        result.append(reinterpret_cast<const char*>(&arr_size), sizeof(arr_size));
        // データを追加
        if (size > 0) {
            result.append(reinterpret_cast<const char*>(arr), size * sizeof(T));
        }
    }

    return result;
}



/**
 * std::vectorの入出力
 */

/// @brief ベクトルをstringに変換する
/// @param vec 変換対象のベクトル
/// @return 変換後の文字列
/// @note データの並びは以下の通り:
///      <type_info:2bytes><vector_size:8bytes><data:...bytes>
template<typename T, typename = std::enable_if_t<std::is_arithmetic_v<T>>>
std::string EncodeVector(const std::vector<T>& vec) {
    if constexpr (std::is_same_v<T, bool>) {
        // bool型の場合: dataメンバがないため特別扱い
        std::vector<char> temp_buffer(vec.size());
        std::copy(vec.begin(), vec.end(), temp_buffer.begin());
        const bool* data_ptr = reinterpret_cast<const bool*>(temp_buffer.data());
        return EncodeArray(data_ptr, vec.size());
    } else {
        return EncodeArray(vec.data(), vec.size());
    }
}

/// @brief エンコードされた文字列からベクトルを取得する
/// @tparam T 取得するベクトルの要素型
/// @param encoded_data エンコードされたデータ
/// @param is_little_endian エンコード時のエンディアン設定 (デフォルト: true)
/// @return 取得したベクトル
/// @throw std::runtime_error encoded_dataの型がTに変換できない場合や
///         encoded_dataが短すぎる場合
template<typename T, typename = std::enable_if_t<std::is_arithmetic_v<T>>>
std::vector<T> DecodeVector(const std::string& encoded_data,
                            const bool is_little_endian = true) {
    size_t offset = 0;

    // 型情報を取得
    if (encoded_data.size() < sizeof(uint16_t)) {
        throw std::runtime_error("Encoded data is too short to contain type info.");
    }
    TypeInfo stored_type_info;
    if (is_little_endian) {
        stored_type_info.Decode(encoded_data[offset + 1], encoded_data[offset]);
    } else {
        stored_type_info.Decode(encoded_data[offset], encoded_data[offset + 1]);
    }
    offset += sizeof(uint16_t);

    // 型変換可能かチェック
    if (!AnalyzeArithmeticType<T>().IsConvertibleFrom(stored_type_info)) {
        throw std::runtime_error("Stored type is not convertible to target type.");
    }

    // ベクトルのサイズを取得
    if (encoded_data.size() < offset + sizeof(uint64_t)) {
        throw std::runtime_error("Encoded data is too short to contain vector size.");
    }
    uint64_t vec_size;
    std::memcpy(&vec_size, encoded_data.data() + offset, sizeof(vec_size));
    offset += sizeof(uint64_t);

    // ベクトルのデータを取得
    // bool型の場合は1bitパッキングされているため特別扱い
    if (stored_type_info.is_bool) {
        // bool型の場合: 1bitパッキングからの復元
        size_t expected_data_size = (static_cast<size_t>(vec_size) + 7) / 8;
        if (encoded_data.size() < offset + expected_data_size) {
            throw std::runtime_error("Encoded data is too short to contain vector data.");
        }

        std::vector<T> vec(vec_size);
        const uint8_t* data_ptr = reinterpret_cast<const uint8_t*>(encoded_data.data() + offset);

        for (uint64_t i = 0; i < vec_size; ++i) {
            // 各ビットを取り出してT型にキャスト
            // 1bit目が最上位ビットになるようにシフト
            vec[i] = static_cast<T>((data_ptr[i / 8] >> (7 - (i % 8))) & 1);
        }
        return vec;
    } else {
        // データ部分のサイズをチェック
        size_t expected_data_size = static_cast<size_t>(vec_size) * stored_type_info.byte_size;
        if (encoded_data.size() < offset + expected_data_size) {
            throw std::runtime_error("Encoded data is too short to contain vector data.");
        }

        // ベクトルを作成
        std::vector<T> vec(vec_size);
        for (uint64_t i = 0; i < vec_size; ++i) {
            vec[i] = ReadValueAndCast<T>(
                encoded_data.data() + offset + i * stored_type_info.byte_size,
                stored_type_info);
        }

        return vec;
    }
}



/**
 * Eigen::Matrixの入出力
 */

/// @brief Eigenの行列を文字列に変換する
/// @param mat 変換対象の行列
/// @return 変換後の文字列
/// @note データの並びは以下の通り:
///      <rows:8bytes><cols:8bytes><is_column_major:1byte>
///      <type_info:2bytes><vector_size:8bytes><data:...bytes>
template<int Rows, int Cols, typename T>
std::string EncodeMatrix(const Eigen::Matrix<T, Rows, Cols>& mat) {
    // 行数、列数、column-majorフラグを取得
    uint64_t rows = static_cast<uint64_t>(mat.rows());
    uint64_t cols = static_cast<uint64_t>(mat.cols());
    bool is_column_major = (mat.Flags & Eigen::RowMajorBit) == 0;

    // 文字列にエンコード
    std::string result;
    try {
        result = EncodeArray(mat.data(), static_cast<size_t>(rows * cols));
    } catch (const std::runtime_error& e) {
        throw;
    }

    // 冒頭に行数・列数・フラグを追加
    std::string prefix;
    prefix.append(reinterpret_cast<const char*>(&rows), sizeof(rows));
    prefix.append(reinterpret_cast<const char*>(&cols), sizeof(cols));
    prefix.append(reinterpret_cast<const char*>(&is_column_major), sizeof(is_column_major));
    result.insert(0, prefix);

    return result;
}

/// @brief 文字列からEigenの行列を取得する
/// @tparam T 取得する行列の要素型
/// @tparam Rows 取得する行列の行数
/// @tparam Cols 取得する行列の列数
/// @param encoded_data エンコードされたデータ
/// @param is_little_endian エンコード時のエンディアン設定 (デフォルト: true)
/// @return 取得した行列 (ColumnMajor)
/// @throw std::runtime_error encoded_dataの型がTに変換できない場合や
///        Rows, Colsと異なるサイズの行列が保存されている場合、
///        encoded_dataが短すぎる場合
template<typename T, int Rows = Eigen::Dynamic, int Cols = Eigen::Dynamic>
Eigen::Matrix<T, Rows, Cols> DecodeMatrix(const std::string& encoded_data,
                                          const bool is_little_endian = true) {
    size_t offset = 0;
    // 行数・列数・フラグを取得
    if (encoded_data.size() < sizeof(uint64_t) * 2 + sizeof(bool)) {
        throw std::runtime_error("Encoded data is too short to contain matrix header.");
    }
    uint64_t stored_rows, stored_cols;
    bool is_column_major;
    std::memcpy(&stored_rows, encoded_data.data() + offset, sizeof(stored_rows));
    offset += sizeof(stored_rows);
    std::memcpy(&stored_cols, encoded_data.data() + offset, sizeof(stored_cols));
    offset += sizeof(stored_cols);
    std::memcpy(&is_column_major, encoded_data.data() + offset, sizeof(is_column_major));
    offset += sizeof(is_column_major);

    // サイズチェック
    if ((Rows != Eigen::Dynamic && static_cast<uint64_t>(Rows) != stored_rows) ||
        (Cols != Eigen::Dynamic && static_cast<uint64_t>(Cols) != stored_cols)) {
        throw std::runtime_error("Stored matrix size does not match target size;"
            " stored: " + std::to_string(stored_rows) + "x" + std::to_string(stored_cols) +
            ", target: " + std::to_string(Rows) + "x" + std::to_string(Cols));
    }

    // データ部分をデコード
    std::vector<T> data_vec;
    try {
        data_vec = DecodeVector<T>(encoded_data.substr(offset), is_little_endian);
    } catch (const std::runtime_error& e) {
        throw;
    }

    // Eigen行列に変換
    Eigen::Matrix<T, Rows, Cols> mat;
    if (is_column_major) {
        mat = Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>>(
            data_vec.data(), static_cast<int>(stored_rows), static_cast<int>(stored_cols));
    } else {
        // row-majorのdata_vecをcolumn-majorに変換してからマッピング
        mat = Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>(
            data_vec.data(), static_cast<int>(stored_rows), static_cast<int>(stored_cols));
    }
    return mat;
}

}  // namespace eigen_io
