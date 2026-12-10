#include <mpi.h>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

using namespace std;

// Formula for variant 3.
double calculateElement(double a, double b)
{
    return 0.62 * b * b + 0.45 * b - 3.6
        + (3.2 * b * b - 0.9) * a + 0.35;
}

int main(int argc, char** argv)
{
    setlocale(LC_ALL, "");
    MPI_Init(&argc, &argv);

    int rank = 0;
    int processCount = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &processCount);

    int n = 0;
    int inputIsValid = 1;

    // Розмір масивів вводиться лише на головному процесі.
    if (rank == 0)
    {
        cout << "Enter N (10000 - 1000000): "; // Введення розміру масиву

        if (!(cin >> n) || n < 10000 || n > 1000000)
        {
            cout << "Error! Wrong N.\n"; // Повідомлення про помилку
            inputIsValid = 0;
        }
    }

    // Усі процеси отримують результат перевірки та значення N.
    MPI_Bcast(&inputIsValid, 1, MPI_INT, 0, MPI_COMM_WORLD);

    if (!inputIsValid)
    {
        MPI_Finalize();
        return 0;
    }

    MPI_Bcast(&n, 1, MPI_INT, 0, MPI_COMM_WORLD);

    vector<double> A;
    vector<double> B;
    vector<double> Csequential;
    vector<double> Cparallel;

    if (rank == 0)
    {
        A.resize(n);
        B.resize(n);
        Csequential.resize(n);
        Cparallel.resize(n);

        // Фіксоване початкове значення забезпечує однакові масиви
        // у запусках з різною кількістю MPI-процесів.
        mt19937_64 generator(2026);
        uniform_real_distribution<double> distribution(-10.0, 10.0);

        for (int i = 0; i < n; ++i)
        {
            A[i] = distribution(generator);
            B[i] = distribution(generator);
        }

        cout << "Arrays A and B are ready.\n"; // Повідомлення про створення масивів
    }

    // Послідовне обчислення виконується лише головним процесом.
    double sequentialTime = 0.0;

    if (rank == 0)
    {
        double start = MPI_Wtime();

        for (int i = 0; i < n; ++i)
            Csequential[i] = calculateElement(A[i], B[i]);

        sequentialTime = MPI_Wtime() - start;

        // Вивід формули та перших 3 обчислень для ручної перевірки.
        cout << "\n--- MANUAL CHECK (FIRST 3 ELEMENTS) ---\n";
        cout << "Formula: c = 0.62 * b^2 + 0.45 * b - 3.6 + (3.2 * b^2 - 0.9) * a + 0.35\n";
        cout << fixed << setprecision(8);
        for (int i = 0; i < 3; ++i)
        {
            cout << "i = " << i
                << " | a = " << A[i]
                << " | b = " << B[i]
                << " | c = " << Csequential[i] << '\n';
        }
        cout << "---------------------------------------\n";
    }

    // Розподіл елементів між процесами. Залишок також розподіляється.
    vector<int> counts(processCount);
    vector<int> displacements(processCount);

    int baseCount = n / processCount;
    int remainder = n % processCount;
    int offset = 0;

    for (int p = 0; p < processCount; ++p)
    {
        counts[p] = baseCount + (p < remainder ? 1 : 0);
        displacements[p] = offset;
        offset += counts[p];
    }

    int localCount = counts[rank];
    vector<double> localA(localCount);
    vector<double> localB(localCount);
    vector<double> localC(localCount);

    // Початок вимірювання паралельного часу.
    MPI_Barrier(MPI_COMM_WORLD);
    double parallelStart = MPI_Wtime();

    // Передача частин масивів від головного процесу до всіх процесів.
    MPI_Scatterv(rank == 0 ? A.data() : nullptr,
        counts.data(), displacements.data(), MPI_DOUBLE,
        localA.data(), localCount, MPI_DOUBLE,
        0, MPI_COMM_WORLD);

    MPI_Scatterv(rank == 0 ? B.data() : nullptr,
        counts.data(), displacements.data(), MPI_DOUBLE,
        localB.data(), localCount, MPI_DOUBLE,
        0, MPI_COMM_WORLD);

    // Кожен процес обчислює лише свою частину масиву C.
    for (int i = 0; i < localCount; ++i)
        localC[i] = calculateElement(localA[i], localB[i]);

    // Збирання частин масиву C на головному процесі.
    MPI_Gatherv(localC.data(), localCount, MPI_DOUBLE,
        rank == 0 ? Cparallel.data() : nullptr,
        counts.data(), displacements.data(), MPI_DOUBLE,
        0, MPI_COMM_WORLD);

    double localParallelTime = MPI_Wtime() - parallelStart;
    double parallelTime = 0.0;

    // Береться найбільший час серед процесів - повний час паралельного запуску.
    MPI_Reduce(&localParallelTime, &parallelTime, 1, MPI_DOUBLE,
        MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0)
    {
        double maxError = 0.0;
        bool resultsMatch = true;

        for (int i = 0; i < n; ++i)
        {
            double error = fabs(Csequential[i] - Cparallel[i]);
            if (error > maxError)
                maxError = error;
            if (error > 1e-12)
                resultsMatch = false;
        }

        cout << fixed << setprecision(6);
        cout << "\n----------- RESULTS -----------\n"; // Заголовок результатів
        cout << "Array size: " << n << '\n'; // Кількість елементів
        cout << "MPI processes: " << processCount << '\n'; // Кількість MPI-процесів
        cout << "Serial time: " << sequentialTime << " sec\n"; // Час послідовного виконання
        cout << "Parallel time: " << parallelTime << " sec\n"; // Час паралельного виконання

        if (parallelTime > 0.0)
        {
            double speedup = sequentialTime / parallelTime;
            double efficiency = speedup / processCount * 100.0;
            cout << "Speedup: " << speedup << '\n'; // Прискорення
            cout << "Efficiency: " << efficiency << " %\n"; // Ефективність
        }

        cout << "Max error: " << maxError << '\n'; // Максимальна похибка
        cout << "Check: "
            << (resultsMatch ? "OK" : "ERROR")
            << '\n'; // Перевірка збігу результатів
    }

    MPI_Finalize();
    return 0;
}
