// One OpenRAVE environment per observation. No simulation thread or trajectory.
#include "openrave-core.h"
#include <algorithm>
#include <iostream>
#include <stdexcept>
using namespace OpenRAVE;
using namespace std;

static Vector read3() {
    Vector v;
    cin >> v.x >> v.y >> v.z;
    return v;
}

struct Link {
    KinBodyPtr body;
    vector<Vector> planes;
    int kind;
    double radius, height;
    void init(EnvironmentBasePtr env, int id) {
        body = RaveCreateKinBody(env);
        body->SetName("body" + to_string(id));
        cin >> kind;
        if (!kind) {
            TriMesh mesh;
            int nv, nf;
            cin >> nv >> nf;
            for (int i=0; i<nv; ++i) mesh.vertices.push_back(read3());
            mesh.indices.resize(3*nf);
            for (auto& j: mesh.indices) cin >> j;
            for (int i=0; i<nf; ++i) {
                Vector p=read3();
                cin >> p.w;
                planes.push_back(p);
            }
            if (!body->InitFromTrimesh(mesh,false)) throw runtime_error("mesh");
        } else {
            cin >> radius >> height;
            KinBody::GeometryInfo g;
            g._type = kind==1 ? GT_Sphere : GT_Cylinder;
            g._vGeomData = Vector(radius,height,0);
            if (!body->InitFromGeometries({g})) throw runtime_error("primitive");
        }
        env->Add(body, IAM_StrictNameChecking);
    }
    bool contains(Vector p) const {
        if (kind==1) return p.lengthsqr3()<=radius*radius;
        if (kind==2) return abs(p.z)<=height/2 && p.x*p.x+p.y*p.y<=radius*radius;
        // A point is a zero-extent box. Inward planes keep the mesh solid.
        OBB o;
        o.pos=p;
        o.extents=Vector(0,0,0);
        o.right=Vector(1,0,0); o.up=Vector(0,1,0); o.dir=Vector(0,0,1);
        return geometry::IsOBBinConvexHull(o,planes);
    }
    bool blocked(const vector<Vector>& cloud) const {
        const auto box=body->ComputeAABB();
        const auto inv=body->GetTransform().inverse();
        auto it=lower_bound(cloud.begin(),cloud.end(),box.pos.x-box.extents.x,
            [](const Vector& p, dReal x){return p.x<x;});
        for (; it!=cloud.end() && it->x<=box.pos.x+box.extents.x; ++it) {
            if (abs(it->y-box.pos.y)<=box.extents.y && abs(it->z-box.pos.z)<=box.extents.z
                && contains(inv * (*it))) return true;
        }
        return false;
    }
};

int main(int argc, char** argv) try {
    if (argc!=2) return 2;
    ios::sync_with_stdio(false);
    cin.exceptions(ios::failbit | ios::badbit);
    RaveInitialize(false,Level_Error);
    if (!RaveLoadPlugin(argv[1])) throw runtime_error("missing ode plugin");
    auto env=RaveCreateEnvironment(0);
    auto checker=RaveCreateCollisionChecker(env,"ode");
    if (!checker || !env->SetCollisionChecker(checker)) throw runtime_error("ode unavailable");
    int n,m,k;
    cin >> n >> m >> k;
    vector<Link> links(n);
    for (int i=0; i<n; ++i) links[i].init(env,i);
    vector<pair<int,int>> pairs(m);
    for (auto& p: pairs) cin >> p.first >> p.second;
    vector<Vector> cloud;
    for (int i=0; i<k; ++i) cloud.push_back(read3());
    sort(cloud.begin(),cloud.end(),[](const Vector& a, const Vector& b){return a.x<b.x;});
    cout << "ready" << endl;
    int num;
    while (cin >> num && num) {
        int hit=-1;
        for (int i=0; i<num; ++i) {
            int id;
            Transform t;
            cin >> id >> t.rot.x >> t.rot.y >> t.rot.z >> t.rot.w;
            t.trans=read3();
            auto& l=links.at(id);
            l.body->SetTransform(t);
            if (hit<0 && l.blocked(cloud)) hit=id;
        }
        if (num==n && hit<0) {
            for (int j=0; j<m; ++j) {
                const auto& p=pairs[j];
                if (checker->CheckCollision(links.at(p.first).body,links.at(p.second).body)) {
                    hit=n+j;
                    break;
                }
            }
        }
        cout << hit << endl;
    }
    env->Destroy();
    return 0;
} catch (const exception& e) {
    cerr << e.what() << endl;
    return 1;
}
