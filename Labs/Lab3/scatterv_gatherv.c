#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

#define N 1000

int main(int argc, char** argv)
{
    int rank, size;

    int *array = NULL;
    int *local_array;

    int *sendcounts;
    int *displs;

    int local_n;

    int local_sum = 0;
    int total_sum = 0;

    int *gathered_sums = NULL;

    MPI_Init(&argc, &argv);

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // ROOT PROCESS
    if(rank == 0)
    {
        array = (int*) malloc(N * sizeof(int));

        for(int i=0;i<N;i++)
            array[i] = i + 1;

        sendcounts = (int*) malloc(size * sizeof(int));
        displs = (int*) malloc(size * sizeof(int));

        int sum = 0;

        for(int i=0;i<size;i++)
        {
            sendcounts[i] = N / size;

            if(i < N % size)
                sendcounts[i]++;

            displs[i] = sum;
            sum += sendcounts[i];
        }

        gathered_sums = (int*) malloc(size * sizeof(int));
    }

    // send local size to each process
    MPI_Scatter(sendcounts,1,MPI_INT,&local_n,1,MPI_INT,0,MPI_COMM_WORLD);

    local_array = (int*) malloc(local_n * sizeof(int));

    // uneven scatter
    MPI_Scatterv(array,sendcounts,displs,MPI_INT,
                 local_array,local_n,MPI_INT,0,MPI_COMM_WORLD);

    // compute local sum
    for(int i=0;i<local_n;i++)
        local_sum += local_array[i];

    printf("Process %d : local sum = %d\n",rank,local_sum);

    // total sum using reduce
    MPI_Reduce(&local_sum,&total_sum,1,MPI_INT,MPI_SUM,0,MPI_COMM_WORLD);

    // prepare arrays for Gatherv
    int *recvcounts = NULL;
    int *rdispls = NULL;

    if(rank == 0)
    {
        recvcounts = (int*) malloc(size * sizeof(int));
        rdispls = (int*) malloc(size * sizeof(int));

        for(int i=0;i<size;i++)
        {
            recvcounts[i] = 1;
            rdispls[i] = i;
        }
    }

    // gather all local sums
    MPI_Gatherv(&local_sum,1,MPI_INT,
                gathered_sums,recvcounts,rdispls,MPI_INT,
                0,MPI_COMM_WORLD);

    if(rank == 0)
    {
        printf("\nLocal sums gathered at root:\n");

        for(int i=0;i<size;i++)
            printf("Process %d sum = %d\n",i,gathered_sums[i]);

        printf("\nTotal sum = %d\n",total_sum);
        printf("Expected sum = %d\n",N*(N+1)/2);

        free(array);
        free(sendcounts);
        free(displs);
        free(gathered_sums);
        free(recvcounts);
        free(rdispls);
    }

    free(local_array);

    MPI_Finalize();

    return 0;
}