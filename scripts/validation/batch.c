// Parallelize independent native MuJoCo worlds. Each mjData belongs to exactly one world.
#include <math.h>
#include <mujoco/mujoco.h>
#include <omp.h>
#include <stdint.h>
#include <string.h>
_Static_assert(sizeof(mjtNum)==sizeof(double), "MuJoCo double build required");

int advance(const mjModel *m, mjData **worlds, int n, int threads, int substeps, int torso,
            int left, int right, int floor_geom, const uint8_t *active, const float *ctrl,
            const float *force, double *state, double *slip) {
    if (mj_version()!=mjVERSION_HEADER || m->nq!=36 || m->nv!=35 || m->nu!=29) return -1;
    int warnings=0;
    #pragma omp parallel for schedule(dynamic,1) num_threads(threads) reduction(+:warnings)
    for (int i=0;i<n;i++) {
        if (!active[i]) continue;
        mjData *d=worlds[i];
        for (int j=0;j<29;j++) d->ctrl[j]=ctrl[29*i+j];
        for (int j=0;j<3;j++) d->xfrc_applied[6*torso+j]=force[3*i+j];
        for (int t=0;t<substeps;t++) {
            mj_step(m,d);
            // mj_step leaves contacts and body velocities for the same pre-integration instant.
            // Mean tangential speed of load-bearing contacts on each foot, integrated over time.
            double sum[2]={0,0};
            int count[2]={0,0};
            for (int k=0;k<d->ncon;k++) {
                const mjContact *c=d->contact+k;
                int g=c->geom[0]==floor_geom ? c->geom[1] : (c->geom[1]==floor_geom ? c->geom[0] : -1);
                if (g<0 || c->efc_address<0) continue;
                int b=m->geom_bodyid[g], f=b==left?0:(b==right?1:-1);
                if (f<0) continue;
                double wrench[6], v[6], r[3], tangent[3];
                mj_contactForce(m,d,k,wrench);
                if (wrench[0]<1.) continue;
                mj_objectVelocity(m,d,mjOBJ_BODY,b,v,0);
                mju_sub3(r,c->pos,d->xipos+3*b);
                mju_cross(tangent,v,r);
                sum[f]+=hypot(tangent[0]+v[3],tangent[1]+v[4]);
                count[f]++;
            }
            for (int j=0;j<2;j++) if (count[j]) {
                slip[2*i]+=m->opt.timestep*sum[j]/count[j];
                slip[2*i+1]+=m->opt.timestep;
            }
        }
        memcpy(state+71*i,d->qpos,36*sizeof(double));
        memcpy(state+71*i+36,d->qvel,35*sizeof(double));
        for (int k=0;k<mjNWARNING;k++) warnings+=d->warning[k].number;
    }
    return warnings;
}
