#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

int main(int argc, char *argv[]) {
    int rank, size;
    int datasize = 10;
    MPI_Status status;

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int *buffer = (int*) malloc(datasize * sizeof(int));


    if (rank == 0) {

        printf("Master process 0 receiving data...\n\n");

        for (int i = 1; i < size; i++) {

            MPI_Recv(buffer, datasize, MPI_INT,
                     MPI_ANY_SOURCE, MPI_ANY_TAG,
                     MPI_COMM_WORLD, &status);
                     

            printf("Process 0 received from %d: ",
                   status.MPI_SOURCE);

            for (int j = 0; j < datasize; j++) {
                printf("%d ", buffer[j]);
            }
            printf("\n");
        }
    }
    else {


        for (int i = 0; i < datasize; i++) {
            buffer[i] = rank * 100 + i;
        }

        MPI_Send(buffer, datasize, MPI_INT,
                 0, rank, MPI_COMM_WORLD);
    }

    MPI_Finalize();
    return 0;
}