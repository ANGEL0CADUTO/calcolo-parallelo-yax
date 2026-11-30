/* 2D block distribution. X starts on row 0; Bcast distributes it down the columns;
 * the reductions along the rows put Y on column 0. */
#include "dist2d.h"
#include <stdlib.h>
#include <string.h>

enum { TAG_A=101, TAG_X, TAG_Y };

int cp_dist_create(cp_dist *d, MPI_Comm comm, const int dims[2], int m, int n, int k) {
    int periods[2]={0,0}, coords[2];
    *d=(cp_dist){.m=m,.n=n,.k=k,.dims={dims[0],dims[1]}};
    MPI_Comm_size(comm,&d->processes);
    MPI_Cart_create(comm,2,d->dims,periods,0,&d->grid);
    MPI_Comm_rank(d->grid,&d->grid_rank);
    MPI_Cart_coords(d->grid,d->grid_rank,2,coords);
    d->my_row=coords[0]; d->my_col=coords[1];
    MPI_Comm_split(d->grid,d->my_row,d->my_col,&d->row);
    MPI_Comm_split(d->grid,d->my_col,d->my_row,&d->col);
    cp_partition(m,dims[0],d->my_row,&d->m0,&d->mloc);
    cp_partition(n,dims[1],d->my_col,&d->n0,&d->nloc);
    return cp_int_count((size_t)d->nloc,(size_t)k,&d->xcount) &&
           cp_int_count((size_t)d->mloc,(size_t)k,&d->ycount);
}

int cp_dist_prepare(cp_dist *d, const double *a, const cp_run_config *run) {
    d->ops=run->ops;
    d->direct=d->dims[1]==1 && !run->reduce_always;
    if (!d->direct) {
        d->partial=cp_alloc_matrix((size_t)d->mloc,(size_t)d->k,run->options.alloc);
        if (!d->partial) return 0;
    }
    d->state=run->ops->prepare(a,d->mloc,d->nloc,d->k,&run->options);
    return d->state!=NULL;
}

void cp_dist_product(const cp_dist *d, double *x, double *y) {
    MPI_Bcast(x,d->xcount,MPI_DOUBLE,0,d->col);
    if (d->direct) { d->ops->run(d->state,x,y); return; }
    d->ops->run(d->state,x,d->partial);
    MPI_Reduce(d->partial,y,d->ycount,MPI_DOUBLE,MPI_SUM,0,d->row);
}

double cp_dist_transfer_s(const cp_dist *d) { return cp_kernel_transfer_s(d->ops,d->state); }

void cp_dist_product_phases(const cp_dist *d, double *x, double *y, int sync, double out[CP_PH_FIELDS]) {
    double wait=0.0, w;
    if (sync) { w=MPI_Wtime(); MPI_Barrier(d->grid); wait+=MPI_Wtime()-w; }
    const double t0=MPI_Wtime();
    MPI_Bcast(x,d->xcount,MPI_DOUBLE,0,d->col);
    const double t1=MPI_Wtime();
    if (sync) { MPI_Barrier(d->grid); wait+=MPI_Wtime()-t1; }
    const double moved_before=cp_dist_transfer_s(d);
    const double t2=MPI_Wtime();
    d->ops->run(d->state,x,d->direct ? y : d->partial);
    const double t3=MPI_Wtime();
    const double moved=cp_dist_transfer_s(d)-moved_before;
    if (sync) { MPI_Barrier(d->grid); wait+=MPI_Wtime()-t3; }
    const double t4=MPI_Wtime();
    if (!d->direct) MPI_Reduce(d->partial,y,d->ycount,MPI_DOUBLE,MPI_SUM,0,d->row);
    const double t5=MPI_Wtime();
    out[CP_PH_BCAST]=t1-t0; out[CP_PH_KERNEL]=t3-t2-moved; out[CP_PH_REDUCE]=t5-t4;
    out[CP_PH_WAIT]=wait;   out[CP_PH_ITER]=t5-t0-moved;
}

void cp_dist_free(cp_dist *d) {
    if (d->state) d->ops->release(d->state);
    free(d->partial);
    MPI_Comm_free(&d->row); MPI_Comm_free(&d->col); MPI_Comm_free(&d->grid);
}

void cp_dist_scatter_a(const cp_dist *d, const double *global, double *local) {
    if (d->grid_rank!=0) {
        if (d->mloc>0 && d->nloc>0) {
            MPI_Datatype row_type;
            MPI_Type_contiguous(d->nloc,MPI_DOUBLE,&row_type);
            MPI_Type_commit(&row_type);
            MPI_Recv(local,d->mloc,row_type,0,TAG_A,d->grid,MPI_STATUS_IGNORE);
            MPI_Type_free(&row_type);
        }
        return;
    }
    for (int rank=0;rank<d->processes;++rank) {
        int coords[2], m0, mloc, n0, nloc;
        MPI_Cart_coords(d->grid,rank,2,coords);
        cp_partition(d->m,d->dims[0],coords[0],&m0,&mloc);
        cp_partition(d->n,d->dims[1],coords[1],&n0,&nloc);
        if (mloc==0 || nloc==0) continue;
        const double *first=global+(size_t)m0*d->n+n0;
        if (rank==0) {
            for (int i=0;i<mloc;++i)
                memcpy(local+(size_t)i*nloc,first+(size_t)i*d->n,sizeof(double)*(size_t)nloc);
        } else {
            /* mloc rows of nloc elements, one every n elements of the global matrix. */
            MPI_Datatype block;
            MPI_Type_vector(mloc,nloc,d->n,MPI_DOUBLE,&block);
            MPI_Type_commit(&block);
            MPI_Send(first,1,block,rank,TAG_A,d->grid);
            MPI_Type_free(&block);
        }
    }
}

void cp_dist_scatter_x(const cp_dist *d, const double *global, double *local) {
    if (d->my_row!=0) return;
    if (d->my_col!=0) {
        MPI_Recv(local,d->xcount,MPI_DOUBLE,0,TAG_X,d->row,MPI_STATUS_IGNORE);
        return;
    }
    memcpy(local,global,sizeof(double)*(size_t)d->xcount);
    for (int c=1;c<d->dims[1];++c) {
        int n0, nloc;
        cp_partition(d->n,d->dims[1],c,&n0,&nloc);
        MPI_Send(global+(size_t)n0*d->k,nloc*d->k,MPI_DOUBLE,c,TAG_X,d->row);
    }
}

void cp_dist_gather_y(const cp_dist *d, const double *local, double *global) {
    if (d->my_col!=0) return;
    if (d->my_row!=0) {
        MPI_Send(local,d->ycount,MPI_DOUBLE,0,TAG_Y,d->col);
        return;
    }
    memcpy(global,local,sizeof(double)*(size_t)d->ycount);
    for (int r=1;r<d->dims[0];++r) {
        int m0, mloc;
        cp_partition(d->m,d->dims[0],r,&m0,&mloc);
        MPI_Recv(global+(size_t)m0*d->k,mloc*d->k,MPI_DOUBLE,r,TAG_Y,d->col,MPI_STATUS_IGNORE);
    }
}
