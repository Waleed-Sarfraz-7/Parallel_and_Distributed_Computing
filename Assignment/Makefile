CC     = gcc
MPICC  = mpicc
CFLAGS = -O2 -Wall -lm

all: sequential parallel

sequential: sequential/sequential.c
	$(CC) $(CFLAGS) -o sequential/sequential sequential/sequential.c

parallel: parallel/parallel.c
	$(MPICC) $(CFLAGS) -o parallel/parallel parallel/parallel.c

clean:
	rm -f sequential/sequential parallel/parallel seq_result.bin par_result.bin

.PHONY: all sequential parallel clean