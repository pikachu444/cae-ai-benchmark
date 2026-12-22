// Tiny prescribed-path harness. Calls the production shell and platen forces.
// Length, time, mass in mm, ms, kg. Work is kN mm = J.
#include "impact_assembly.cpp"
#include <cstdio>

extern "C" int probe33(
    int mode, int n, int m, const V* X, const int* Q, const int* ptr, const int* idx,
    const int* fixed, const double* grad, const double* area, const double* h,
    const double* material, int nt, const double* times, double limit, double* data) {
    try {
        Shape model(n,m,X,Q,ptr,idx,fixed,grad,area,h,material);
        vector<V> x(X,X+n),v(n),f(n);
#ifdef HIDENN_WELD_SPIN
        vector<WeldSpin> joints;
        if(mode==5)joints.emplace_back(model,0,4);
#endif
        double mass=0;
        for (double value:model.mass) mass+=value;
        // Velocity pulse only on one free corner of the upper sheet.
        if(mode==4 || mode==5) v[7].z=5.;
        Platen plate{{5,5,1.5},{1,0,0},{0,0,-1},10,10,.5,0};
        double tool_mass=400*material[0],z=0,vz=-5,peak=0,prior=0;
        for(int frame=0;frame<nt;++frame){
            double start=frame?times[frame-1]:0;
            int count=max(1,(int)ceil((times[frame]-start)/limit));
            double dt=(times[frame]-start)/count;
            for(int k=0;k<count;++k) {
                double time=start+dt*(k+1);
                fill(f.begin(),f.end(),V{});
                if(mode==0) { // Exact rigid motion, no interpolation chords.
                    double w=M_PI/.4, a=w*time;
                    for(int i=0;i<n;++i){
                        x[i]={X[i].x*cos(a)-X[i].y*sin(a),X[i].x*sin(a)+X[i].y*cos(a),0};
                        v[i]={-w*x[i].y,w*x[i].x,0};
                    }
                }
                if(mode==1) {
                    for(int i=0;i<n;++i) {
                        x[i].x=X[i].x*(1+.05*time);
                        v[i].x=X[i].x*.05;
                    }
                }
                if(mode==2) {
                    // Two isometric panels. The common edge spans one dual cell
                    // of area 100, with curvature theta/10 and no membrane strain.
                    for(int i : {4,5}) {
                        x[i].x=10+10*cos(time);
                        x[i].z=-10*sin(time);
                        v[i].x=-10*sin(time);
                        v[i].z=-10*cos(time);
                    }
                }
                model.forces(x.data(),v.data(),f.data(),dt);
                if(frame==0 || mode<=2) continue;
                double kick=.5*(prior+dt);
                if(mode==3){
                    double reaction=barrier(model,plate,x.data(),v.data(),f.data(),z,vz,peak,model.elastic,tool_mass/4);
                    vz+=reaction*kick/tool_mass;
                    z+=vz*dt;
                }else{
                    for(int i:model.active) if(!fixed[i]){
                        v[i]+=f[i]*(kick/model.mass[i]);
                    }
#ifdef HIDENN_WELD_SPIN
                    for(auto &joint:joints)joint.project(x.data(),v.data());
#endif
                    for(int i:model.active) if(!fixed[i]){
                        x[i]+=v[i]*dt;
                    }
                    if(mode==5){
                        // Same length constraint as assembly(). No rotational DOF.
                        V line=x[0]-x[4];
                        V corr=line*(1/len(line)-1);
                        x[0]+=corr*.5;
                        x[4]-=corr*.5;
                        v[0]+=corr*(.5/dt);
                        v[4]-=corr*(.5/dt);
                    }
                    if(mode==6) for(int i=n-16;i<n;++i){
                        x[i].z=X[i].z-10*time;
                        v[i].z=-10;
                    }
                }
                prior=dt;
            }
            double* d=data+frame*12;
            d[0]=mass+(mode==3?tool_mass:0.);
            d[1]=model.elastic+model.dissip;
            d[2]=model.dissip;
            d[3]=model.peak_ep;
            d[4]=x[0].z-X[0].z;
            d[5]=(mode==6?x[48].x-X[48].x:0.);
            d[6]=vz;
            d[7]=peak;
            for(int i=0;i<3;++i) d[8+i]=model.mass[i];
            d[11]=z;
            for(int i=0;i<12;++i)if(!isfinite(d[i]))return frame+1;
        }
        return 0;
    }catch(const exception &error){
        fprintf(stderr,"%s\n",error.what());
        return -1;
    }
}
