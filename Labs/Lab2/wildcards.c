
#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

int main(int argc, char *argv[]) {
    int mynode, totalnodes;
    int arr_size = 10;
    MPI_Status status;

    MPI_Init(&argc, &argv);
    MPI_Comm_size(MPI_COMM_WORLD, &totalnodes);
    MPI_Comm_rank(MPI_COMM_WORLD, &mynode);

    if (mynode != 0) {
        // Each worker generates its own array
        int *send_arr = (int*) malloc(arr_size * sizeof(int));
        for (int i = 0; i < arr_size; i++) {
            send_arr[i] = mynode * 100 + i;
        }
        // Send to process 0 with tag = rank
        MPI_Send(send_arr, arr_size, MPI_INT, 0, mynode, MPI_COMM_WORLD);
        free(send_arr);

    } else {
        // Master receives from ANY source
        int *recv_arr = (int*) malloc(arr_size * sizeof(int));
        for (int j = 1; j < totalnodes; j++) {
            MPI_Recv(recv_arr, arr_size, MPI_INT, MPI_ANY_SOURCE,
                     MPI_ANY_TAG, MPI_COMM_WORLD, &status);
            int src = status.MPI_SOURCE;
            printf("Process 0 received from %d: ", src);
            for (int k = 0; k < arr_size; k++) {
                printf("%d ", recv_arr[k]);
            }
            printf("\n");
        }
        free(recv_arr);
    }

    MPI_Finalize();
    return 0;
}
