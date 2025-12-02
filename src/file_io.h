/**
 * @file file_io.h
 * @brief バイナリファイルへの出力、バイナリファイルからの変換を行う関数群
 * @author Yayoi Habami
 * @date 2025-12-02
 * @copyright 2025 Yayoi Habami
 */
#pragma once

#include <fstream>
#include <string>
#include <type_traits>
#include <vector>

#include <Eigen/Core>

#include "./string_io.h"

namespace eigen_io {

/**
 * std::vectorの入出力
 */

/// @brief vectorをバイナリファイルに出力する
/// @param filename 出力先のファイル名
/// @param vec 出力対象のvector
/// @throw std::runtime_error ファイルを開けない場合
template<typename T, typename = std::enable_if_t<std::is_arithmetic_v<T>>>
void SaveVectorAsBinary(const std::string& filename, const std::vector<T>& vec) {
    std::string encoded_data = EncodeVector(vec);
    std::ofstream ofs(filename, std::ios::binary);
    if (!ofs) {
        throw std::runtime_error("Failed to open file for writing: " + filename);
    }
    ofs.write(encoded_data.data(), static_cast<std::streamsize>(encoded_data.size()));
    ofs.close();
}

/// @brief バイナリファイルからvectorを読み込む
/// @tparam T 読み込むvectorの要素型
/// @param filename 読み込み元のファイル名
/// @return 読み込んだvector
/// @throw std::runtime_error ファイルを開けない場合や、保存された型からTに変換できない場合、
///        ファイルの内容が不正な場合
template<typename T, typename = std::enable_if_t<std::is_arithmetic_v<T>>>
std::vector<T> LoadVectorFromBinary(const std::string& filename) {
    std::ifstream ifs(filename, std::ios::binary);
    if (!ifs) {
        throw std::runtime_error("Failed to open file for reading: " + filename);
    }
    std::string encoded_data((std::istreambuf_iterator<char>(ifs)),
                             std::istreambuf_iterator<char>());
    ifs.close();

    // 取得したデータをデコード
    try {
        return DecodeVector<T>(encoded_data);
    } catch (const std::runtime_error& e) {
        throw;
    }
}



/**
 * Eigen::Matrixの入出力
 */

/// @brief Eigenの行列をバイナリファイルに出力する
/// @param filename 出力先のファイル名
/// @param mat 出力対象の行列
/// @throw std::runtime_error ファイルを開けない場合
template<int Rows, int Cols, typename T>
void SaveMatrixAsBinary(const std::string& filename,
                        const Eigen::Matrix<T, Rows, Cols>& mat) {
    std::string encoded_data = EncodeMatrix(mat);
    std::ofstream ofs(filename, std::ios::binary);
    if (!ofs) {
        throw std::runtime_error("Failed to open file for writing: " + filename);
    }
    ofs.write(encoded_data.data(), static_cast<std::streamsize>(encoded_data.size()));
    ofs.close();
}

/// @brief バイナリファイルからEigenの行列を読み込む
/// @tparam T 読み込む行列の要素型
/// @tparam Rows 読み込む行列の行数
/// @tparam Cols 読み込む行列の列数
/// @param filename 読み込み元のファイル名
/// @throw std::runtime_error ファイルを開けない場合や、保存された型からTに変換できない場合、
///        ファイルの内容が不正な場合
/// @note `LoadMatrixFromBinary<double, Eigen::Dynamic, Eigen::Dynamic>`として呼び出せば、
///       サイズに関する例外は発生しない。
template<typename T, int Rows = Eigen::Dynamic, int Cols = Eigen::Dynamic>
Eigen::Matrix<T, Rows, Cols> LoadMatrixFromBinary(const std::string& filename) {
    std::ifstream ifs(filename, std::ios::binary);
    if (!ifs) {
        throw std::runtime_error("Failed to open file for reading: " + filename);
    }
    std::string encoded_data((std::istreambuf_iterator<char>(ifs)),
                             std::istreambuf_iterator<char>());
    ifs.close();

    // 取得したデータをデコード
    try {
        return DecodeMatrix<T, Rows, Cols>(encoded_data);
    } catch (const std::runtime_error& e) {
        throw;
    }
}

/// @brief 複数の同じ形式の行列をバイナリファイルに連続して保存する
/// @param filename 出力先のファイル名
/// @param mats 出力対象の行列群
/// @throw std::runtime_error ファイルを開けない場合
template<int Rows, int Cols, typename T>
void SaveMatricesAsBinary(const std::string& filename,
                           const std::vector<Eigen::Matrix<T, Rows, Cols>>& mats) {
    std::ofstream ofs(filename, std::ios::binary);
    if (!ofs) {
        throw std::runtime_error("Failed to open file for writing: " + filename);
    }

    // <num_matrices:8bytes><bytes1:8bytes><matrix1:...bytes><bytes2:8bytes><matrix2:...bytes>...
    // 行列数を先頭に記録
    uint64_t num_matrices = static_cast<uint64_t>(mats.size());
    ofs.write(reinterpret_cast<const char*>(&num_matrices), sizeof(num_matrices));

    // 各行列を連続して保存
    for (const auto& mat : mats) {
        std::string encoded_data = EncodeMatrix(mat);
        uint64_t data_size = static_cast<uint64_t>(encoded_data.size());
        // 行列データのサイズを記録
        ofs.write(reinterpret_cast<const char*>(&data_size), sizeof(data_size));
        // 行列データを記録
        ofs.write(encoded_data.data(), static_cast<std::streamsize>(encoded_data.size()));
    }
    ofs.close();
}

/// @brief バイナリファイルから複数の同じ形式の行列を連続して読み込む
/// @tparam T 読み込む行列の要素型
/// @tparam Rows 読み込む行列の行数
/// @tparam Cols 読み込む行列の列数
/// @param filename 読み込み元のファイル名
/// @return 読み込んだ行列群
/// @throw std::runtime_error ファイルを開けない場合や、保存された型からTに変換できない場合、
///        ファイルの内容が不正な場合
/// @note `LoadMatricesFromBinary<double, Eigen::Dynamic, Eigen::Dynamic>`として呼び出せば、
///       サイズに関する例外は発生しない。
template<typename T, int Rows = Eigen::Dynamic, int Cols = Eigen::Dynamic>
std::vector<Eigen::Matrix<T, Rows, Cols>>
LoadMatricesFromBinary(const std::string& filename) {
    std::ifstream ifs(filename, std::ios::binary);
    if (!ifs) {
        throw std::runtime_error("Failed to open file for reading: " + filename);
    }

    // 行列数を取得
    uint64_t num_matrices = 0;
    ifs.read(reinterpret_cast<char*>(&num_matrices), sizeof(num_matrices));

    std::vector<Eigen::Matrix<T, Rows, Cols>> mats;
    mats.reserve(static_cast<size_t>(num_matrices));

    // 各行列を連続して読み込み
    for (uint64_t i = 0; i < num_matrices; ++i) {
        // 行列データのサイズを取得
        uint64_t data_size = 0;
        ifs.read(reinterpret_cast<char*>(&data_size), sizeof(data_size));

        // 行列データを取得
        std::string encoded_data(data_size, '\0');
        ifs.read(&encoded_data[0], static_cast<std::streamsize>(data_size));

        // 行列データをデコードして格納
        try {
            Eigen::Matrix<T, Rows, Cols> mat = DecodeMatrix<T, Rows, Cols>(encoded_data);
            mats.push_back(mat);
        } catch (const std::runtime_error& e) {
            throw;
        }
    }
    ifs.close();

    return mats;
}

}  // namespace eigen_io
