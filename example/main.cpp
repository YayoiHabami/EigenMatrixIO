/**
 * @file main.cpp
 * @brief テスト用のメインプログラム
 * @author Yayoi Habami
 * @date 2025-12-02
 * @copyright 2025 Yayoi Habami
 */
#include <chrono>
#include <iostream>
#include <string>
#include <vector>

#include <Eigen/Core>

#include "./../src/file_io.h"

/// @brief ベクトルを標準出力に表示する
/// @param vec 表示するベクトル
template<typename T>
void PrintVector(const std::vector<T>& vec) {
    std::cout << "(";
    for (size_t i = 0; i < vec.size(); ++i) {
        const T& val = vec[i];
        if constexpr (std::is_same_v<T, bool>) {
            std::cout << (val ? "true" : "false");
        } else {
            std::cout << val;
        }

        // 要素の間にスペースを入れる
        if (i != vec.size() - 1)  std::cout << " ";
    }
    std::cout << ")" << std::endl;
}

/// @brief Eigen::Matrixを比較する
template<typename T, int Rows1, int Cols1, int Rows2, int Cols2>
bool AreMatricesEqual(
    const Eigen::Matrix<T, Rows1, Cols1>& mat1,
    const Eigen::Matrix<T, Rows2, Cols2>& mat2,
    double tol = 1e-9) {
    // サイズが異なる場合は不一致
    if (mat1.rows() != mat2.rows() || mat1.cols() != mat2.cols()) {
        return false;
    }

    // 各要素を比較
    for (int i = 0; i < mat1.rows(); ++i) {
        for (int j = 0; j < mat1.cols(); ++j) {
            if (std::abs(mat1(i, j) - mat2(i, j)) > tol) {
                return false;
            }
        }
    }

    // 連続してEigen::Matrixを保存
    std::vector<size_t> cols = {2028900, 423, 8123, 26808};
    std::vector<Eigen::Matrix3Xd> matrices;
    for (size_t i = 0; i < cols.size(); ++i) {
        matrices.push_back(Eigen::Matrix3Xd::Random(3, cols[i]));
    }
    eigen_io::SaveMatricesAsBinary("matrices.bin", matrices);
    auto loaded_matrices =
        eigen_io::LoadMatricesFromBinary<double, 3, Eigen::Dynamic>("matrices.bin");
    for (size_t i = 0; i < loaded_matrices.size(); ++i) {
        std::cout << "Loaded matrices[" << i << "] (size: "
                  << loaded_matrices[i].rows() << "x" << loaded_matrices[i].cols() << ")"
                  << std::endl;
    }

    return true;
}

void FileIOTest() {
    // floatのベクトルを保存・読み込み
    std::vector<float> vec = {1.0, 2.0, 3.0, 4.0, 5.0};
    eigen_io::SaveVectorAsBinary("vector.bin", vec);
    // floatとして読み込み
    auto loaded_vec = eigen_io::LoadVectorFromBinary<float>("vector.bin");
    std::cout << "Loaded vector (f): ";
    PrintVector(loaded_vec);
    // doubleとして読み込み
    auto loaded_vec_d = eigen_io::LoadVectorFromBinary<double>("vector.bin");
    std::cout << "Loaded vector (d): ";
    PrintVector(loaded_vec_d);

    // boolのベクトルを保存・読み込み
    std::vector<bool> bool_vec = {
            true, false, true, true, false,
            false, true, true, true, true, false};
    eigen_io::SaveVectorAsBinary("bool_vector.bin", bool_vec);
    auto loaded_bool_vec = eigen_io::LoadVectorFromBinary<bool>("bool_vector.bin");
    std::cout << "Loaded vector (bool): ";
    PrintVector(loaded_bool_vec);

    // Eigen::Matrixの保存・読み込み
    Eigen::MatrixXd mat(3, 1000000);
    mat.setRandom();
    auto start = std::chrono::high_resolution_clock::now();
    eigen_io::SaveMatrixAsBinary("matrix.bin", mat);
    auto loaded_mat = eigen_io::LoadMatrixFromBinary<double, 3, Eigen::Dynamic>("matrix.bin");
    std::cout << "Matrix Loaded (" << (AreMatricesEqual(mat, loaded_mat) ? "success" : "failure")
              << "; size: " << loaded_mat.rows() << "x" << loaded_mat.cols() << ")" << std::endl;
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
    std::cout << "Time taken to save and load matrix: " << duration << " ms" << std::endl;
}

int main() {
    try {
        FileIOTest();
    } catch (const std::exception& e) {
        std::cerr << "Error during Input/Output: " << e.what() << std::endl;
    }

    return 0;
}
