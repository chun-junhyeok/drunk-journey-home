// 주정뱅이 집 보내기 V5.1 / Visual Studio 2022 / C++17 / raylib
// 수업 개념: Random, Sine Wave, Differentiation, Integration, Matrix, RNN, RGB Image
// 주의: 취기 등 모든 수치는 실제 인체 반응이 아닌 게임용 가상 모델이다.
#include "raylib.h" // 게임 구현 / 그래픽과 입력
#include <algorithm> // C++ / 정렬 및 범위 제한
#include <array> // 행렬 / 고정 크기 벡터
#include <cmath> // 수학 / 삼각함수, 지수함수
#include <random> // 랜덤 / 독립 난수 생성기
#include <vector> // C++ / 시계열 저장
#include <queue> // 알고리즘 / BFS
#include <fstream> // 파일 입출력 / CSV, 모델 저장
#include <filesystem> // 파일 입출력 / 결과 폴더 생성 (C++17)
#include <string> // C++ / 문자열
#include <chrono> // 파일 입출력 / 실행별 파일 이름
#include <iostream> // C++ / 학습 진행 출력
#include <numeric> // 수치 연산 / 인덱스 초기화
#include <cstdio> // C++ / 측정 결과 표 출력 (printf)
using namespace std;
constexpr int W = 900, H = 700, R = 13, C = 19, TILE = 44, MX = 32, MY = 100; // 지도 / 화면 및 격자 크기
constexpr float PI_ = 3.14159265f, RAD = 10, DT = 1.0f / 60; // 적분 / 고정 시간 간격, 충돌 반경
constexpr int F = 12, S = 20, N = 24, O = 4; // RNN / 입력 특징, 시퀀스 길이, 은닉 크기, 출력 수
using Features = array<float, F>; // 행렬 / 입력 벡터
using Label = array<float, O>; // ML / 다중 위험 정답 벡터
using Sequence = array<Features, S>; // RNN / 2초간 10Hz 시계열
mt19937 gameRng(random_device{}()); // 랜덤 / 실제 플레이용 난수 엔진
float clip(float x, float a = 0, float b = 100) { // 수치 연산 / 범위 제한
    return max(a, min(b, x));
}
float uniform(mt19937& g) { // 랜덤 / 균등분포 [0,1)
    return generate_canonical<float, 24>(g);
}
float myGauss(mt19937& g) { // 랜덤 / Box-Muller 표준정규분포
    float u = max(1e-7f, uniform(g)); // 랜덤 / log(0)을 방지한 균등 난수 U1
    return sqrtf(-2 * logf(u)) * cosf(2 * PI_ * uniform(g)); // 랜덤 / Box-Muller 표준정규분포
}
float dist(Vector2 a, Vector2 b) { // 벡터 / 유클리드 거리
    return hypotf(a.x - b.x, a.y - b.y);
}
Vector2 center(int id) { // 배열 / 격자 인덱스 좌표 변환
    return { MX + (id % C + .5f) * TILE,MY + (id / C + .5f) * TILE };
}
struct Map { // 배열 / 미로와 장애물
    int grid[R][C]{};
    vector<Rectangle> walls;
    vector<Vector2> holes;
    vector<int> route;
    Vector2 start{}, goal{};
};
void carve(Map& m, int r, int c, mt19937& g) { // 알고리즘 / 재귀 DFS 미로 생성
    m.grid[r][c] = 0; // 배열 / 방문 칸을 통로로 변경
    array<int, 4> order{ 0,1,2,3 }; // 랜덤 / 탐색 순서 무작위화
    shuffle(order.begin(), order.end(), g);
    int dr[] = { -2,2,0,0 }, dc[] = { 0,0,-2,2 }; // 배열 / 탐색 방향
    for (int i : order) { // DFS / 중간 벽 제거 후 재귀 탐색
        int a = r + dr[i], b = c + dc[i];
        if (a > 0 && a < R - 1 && b>0 && b < C - 1 && m.grid[a][b]) {
            m.grid[(r + a) / 2][(c + b) / 2] = 0;
            carve(m, a, b, g);
        }
    }
}
vector<int> route(const Map& m) { // 알고리즘 / BFS 최단 경로 탐색
    int start = C + 1, goal = (R - 2) * C + C - 2; // 배열 / 부모 및 방문 기록
    vector<int> par(R * C, -1);
    queue<int> q;
    q.push(start);
    par[start] = start;
    int dr[] = { -1,1,0,0 }, dc[] = { 0,0,-1,1 }; // 배열 / 인접 방향
    while (!q.empty()) { // BFS / 연결된 통로 방문
        int id = q.front();
        q.pop();
        for (int k = 0; k < 4; k++) {
            int r = id / C + dr[k], c = id % C + dc[k];
            if (r < 0 || r >= R || c < 0 || c >= C)continue;
            int j = r * C + c;
            if (!m.grid[r][c] && par[j] < 0) {
                par[j] = id;
                q.push(j);
            }
        }
    }
    vector<int> p; // 알고리즘 / 부모 역추적
    if (par[goal] < 0)return p;
    for (int j = goal; j != start; j = par[j])p.push_back(j);
    p.push_back(start);
    reverse(p.begin(), p.end());
    return p;
}
Map generate(int level, mt19937& g) { // 랜덤 / 매회 새로운 미로 생성
    Map m; // 배열 / 벽 초기화와 미로 생성
    for (auto& row : m.grid)for (int& x : row)x = 1;
    carve(m, 1, 1, g);
    for (int r = 1; r < R - 1; r++)for (int c = 1; c < C - 1; c++)if (m.grid[r][c] && ((!m.grid[r - 1][c] && !m.grid[r + 1][c]) || (!m.grid[r][c - 1] && !m.grid[r][c + 1])) && uniform(g) < .1f)m.grid[r][c] = 0; // 랜덤 / 우회로 추가
    m.start = center(C + 1); // BFS / 안전 귀가 경로 확보
    m.goal = center((R - 2) * C + C - 2);
    m.route = route(m);
    vector<int> candidates; // 배열 / 맨홀 후보
    for (int r = 0; r < R; r++)for (int c = 0; c < C; c++) { // 좌표 / 벽과 안전 경로 밖 후보 생성
        int id = r * C + c;
        if (m.grid[r][c])m.walls.push_back({ float(MX + c * TILE),float(MY + r * TILE),float(TILE),float(TILE) });
        else if (find(m.route.begin(), m.route.end(), id) == m.route.end())candidates.push_back(id);
    }
    shuffle(candidates.begin(), candidates.end(), g); // 랜덤 / 맨홀 배치 및 지도 반환
    for (int i = 0; i < min(level * 3, int(candidates.size())); i++)m.holes.push_back(center(candidates[i]));
    return m;
}
bool wallAt(const Map& m, Vector2 pos) { // 기하학 / 원과 사각형 충돌
    int c = int(floorf((pos.x - MX) / TILE)), r = int(floorf((pos.y - MY) / TILE)); // 좌표 / 인접 격자 계산
    if (r < 0 || r >= R || c < 0 || c >= C)return true; // 조건문 / 맵 외부 차단
    for (int y = max(0, r - 1); y <= min(R - 1, r + 1); y++)for (int x = max(0, c - 1); x <= min(C - 1, c + 1); x++)if (m.grid[y][x] && CheckCollisionCircleRec(pos, RAD, { float(MX + x * TILE),float(MY + y * TILE),float(TILE),float(TILE) }))return true; // 기하학 / 인접 벽만 충돌 검사
    return false;
}
struct Input { // 게임 구현 / 실제 및 자동 입력 공통 구조
    float x = 0, y = 0;
    bool run = false, wake = false;
};
struct Player { // 게임 모델 / 상태 및 기록
    Vector2 pos{}, vel{};
    float acc = 0, drunk = 60, nausea = 35, energy = 100, noise = 0, angle = 0, idle = 0, sleepLimit = 10, hit = 0, vomit = 0, fall = 0, distance = 0;
    bool sleep = false, run = false, moving = false, dead = false;
    int hits = 0, vomits = 0, falls = 0, sleeps = 0, wakes = 0;
};
Player reset(const Map& m, int level) { // 게임 설정 / 난이도 초기화
    Player p;
    p.pos = m.start;
    p.drunk = 30.f * level;
    p.nausea = 5 + 15.f * level;
    p.sleepLimit = level == 1 ? 15 : level == 2 ? 10 : 7;
    return p;
}
void stop(Player& p) { // 게임 구현 / 이동 정지
    p.vel = {};
    p.acc = 0;
    p.run = p.moving = false;
}
void puke(Player& p) { // 게임 모델 / 구토 상태 시작
    p.vomit = 3;
    p.vomits++;
    p.nausea = 55;
    p.energy = clip(p.energy - 15);
    stop(p);
}
Label step(Player& p, const Map& m, Input in, float t, float dt, mt19937& g) { // 시뮬레이션 / 실제 게임과 학습에서 같은 물리 함수 사용
    Label event{}; // 적분 / 취기 감소, 해당 프레임 이벤트 초기화
    p.drunk = clip(p.drunk - .04f * dt);
    if (p.dead)return event; // 게임 구현 / 추락 후 종료
    if (p.vomit > 0) { // 적분 / 구토 지속시간 감소
        p.vomit = max(0.f, p.vomit - dt);
        stop(p);
        return event;
    }
    if (p.fall > 0) { // 적분 / 넘어짐 지속시간 감소
        p.fall = max(0.f, p.fall - dt);
        stop(p);
        return event;
    }
    if (p.sleep) { // 게임 구현 / 수면 및 깨우기
        stop(p);
        if (in.wake && ++p.wakes >= 5) {
            p.sleep = false;
            p.idle = 0;
            p.wakes = 0;
            p.energy = clip(p.energy + 15);
        }
        return event;
    }
    if (p.hit > 0) { // 적분 / 충돌 제한 시간
        p.hit = max(0.f, p.hit - dt);
        stop(p);
        return event;
    }
    if (p.nausea >= 100) { // ML / 구토 발생 순간 라벨
        puke(p);
        event[0] = 1;
        return event;
    }
    p.moving = in.x != 0 || in.y != 0; // 논리 연산 / 이동 및 달리기 판정
    p.run = p.moving && in.run && p.energy > 5;
    p.idle = p.moving ? 0 : p.idle + dt; // 적분 / 정지 시간 누적
    if (p.idle >= p.sleepLimit) { // 게임 구현 / 수면 전환
        p.sleep = true;
        p.sleeps++;
        p.wakes = 0;
        stop(p);
        return event;
    }
    Vector2 old = p.vel, target{}; // 미분 / 이전 속도 저장
    if (p.moving) { // 랜덤 / 시간 상관 가우시안 오차
        float sigma = p.drunk * .45f * PI_ / 180, rho = expf(-dt / .25f);
        p.noise = rho * p.noise + sqrtf(1 - rho * rho) * sigma * myGauss(g);
        p.angle = atan2f(in.y, in.x) + p.noise + p.drunk * .33f * PI_ / 180 * sinf(2 * PI_ * 1.2f * t); // 사인파 / 규칙적인 비틀거림과 난수 합성
        float speed = (p.run ? 170.f : 100.f) * (p.energy < 20 ? .6f : 1.f); // 삼각함수 / 속도 성분 분해
        target = { speed * cosf(p.angle),speed * sinf(p.angle) };
    }
    float a = 1 - expf(-dt / .12f); // 수치 연산 / 관성 효과
    p.vel.x += (target.x - p.vel.x) * a;
    p.vel.y += (target.y - p.vel.y) * a;
    p.acc = dist(old, p.vel) / dt; // 미분 / 가속도와 정규화 속력
    float speed = hypotf(p.vel.x, p.vel.y), d = p.drunk / 100, v = speed / 170;
    p.nausea = clip(p.nausea + (30 * d * v * v + .004f * p.acc - 3) * dt); // 적분 / 메스꺼움 변화율 누적
    p.energy = clip(p.energy + (p.run ? -3.f : p.moving ? -.5f : 4.f) * dt); // 적분 / 체력 변화
    if (p.nausea >= 100) { // ML / 구토 이벤트 기록
        puke(p);
        event[0] = 1;
        return event;
    }
    if (p.run && p.acc > 450 && speed > 100 && uniform(g) < 1 - expf(-2 * d * dt)) { // 랜덤 / 프레임 시간에 따른 넘어짐 확률
        p.fall = 2;
        p.falls++;
        p.energy = clip(p.energy - 8);
        stop(p);
        event[2] = 1;
        return event;
    }
    Vector2 next{ p.pos.x + p.vel.x * dt,p.pos.y + p.vel.y * dt }; // 적분 / 오일러 위치 갱신
    if (wallAt(m, next)) { // 기하학 / 벽 충돌과 라벨
        p.hits++;
        p.hit = p.run ? 1.5f : .5f;
        p.energy = clip(p.energy - (p.run ? 8 : 3));
        p.nausea = clip(p.nausea + 7);
        stop(p);
        event[1] = 1;
        return event;
    }
    p.distance += dist(p.pos, next); // 적분 / 누적 이동 거리
    p.pos = next;
    for (auto h : m.holes)if (dist(p.pos, h) < 17) { // 기하학 / 맨홀 추락 및 게임 오버
        p.dead = true;
        stop(p);
        event[3] = 1;
        break;
    }
    return event; // ML / 현재 프레임에 새로 발생한 이벤트 반환
}
// ==================== RNN 입력 및 학습 ====================
Features features(const Player& p, const Map& m) { // ML / 현재 상태를 12개 특징으로 변환
    float wall = 120, hole = 200, approachWall = 0, approachHole = 0, speed = hypotf(p.vel.x, p.vel.y); // 벡터 / 거리와 접근 방향 초기화
    Vector2 ahead = p.pos; // 벡터 / 이동 방향 10px 앞 위치
    if (speed > 1) {
        ahead.x += p.vel.x / speed * 10;
        ahead.y += p.vel.y / speed * 10;
    }
    for (auto w : m.walls) { // 기하학 / 가장 가까운 벽 거리 및 접근 정도
        Vector2 nearest{ clip(p.pos.x,w.x,w.x + w.width),clip(p.pos.y,w.y,w.y + w.height) };
        float d = dist(p.pos, nearest);
        if (d < wall) {
            wall = d;
            Vector2 q{ clip(ahead.x,w.x,w.x + w.width),clip(ahead.y,w.y,w.y + w.height) };
            approachWall = clip((d - dist(ahead, q)) / 10, -1, 1);
        }
    }
    for (auto h : m.holes) { // 벡터 / 맨홀 거리 및 접근 정도
        float d = dist(p.pos, h);
        if (d < hole) {
            hole = d;
            approachHole = clip((d - dist(ahead, h)) / 10, -1, 1);
        }
    }
    return { clip(speed / 170,0,1),clip(p.acc / 1500,0,1),p.drunk / 100,p.nausea / 100,p.energy / 100,wall / 120,hole / 200,approachWall,approachHole,p.run ? 1.f : 0.f,p.moving ? 1.f : 0.f,(p.sleep || p.hit > 0 || p.fall > 0 || p.vomit > 0) ? 1.f : 0.f }; // ML / 입력 정규화, 미래 정보는 사용하지 않음
}
struct Sample { // RNN / 입력 20시점과 미래 1초 정답
    Sequence x{};
    Label y{};
};
struct Frame { // ML / 0.1초 구간 상태 및 실제 이벤트
    Features x{};
    Label event{};
};
struct RNN { // RNN / 직접 구현한 vanilla recurrent neural network
    array<array<float, F>, N> wx{}; // 행렬·RNN / 입력 가중치 W_x (24 x 12)
    array<array<float, N>, N> wh{}; // 행렬·RNN / 순환 가중치 W_h (24 x 24)
    array<float, N> b{}; // RNN / 은닉층 편향 벡터 (24)
    array<array<float, N>, O> wy{}; // 행렬·RNN / 출력 가중치 W_y (4 x 24)
    Label by{}; // RNN / 출력층 편향 벡터 (4)
    Label threshold{ .5f,.5f,.5f,.5f }; // ML / 위험별 경고 임계값, 검증 데이터로 조정
    using Hidden = array<float, N>; // RNN / 시간별 은닉 상태 저장
    using Trace = array<Hidden, S + 1>;
    static float sigmoid(float z) { // ML / 0~1 위험 점수 출력 활성화 함수
        return 1 / (1 + expf(-clip(z, -30, 30)));
    }
    void init(mt19937& g) { // ML / 작은 랜덤 가중치 초기화
        for (auto& row : wx)for (float& w : row)w = .12f * myGauss(g);
        for (auto& row : wh)for (float& w : row)w = .08f * myGauss(g);
        for (auto& row : wy)for (float& w : row)w = .12f * myGauss(g);
        b = {};
        by = {};
    }
    Label forward(const Sequence& x, Trace& h)const { // RNN / 순전파
        h = {}; // RNN / 초기 은닉 상태 0
        for (int t = 0; t < S; t++)for (int i = 0; i < N; i++) { // 행렬·RNN / h_t=tanh(Wx*x_t+Wh*h_(t-1)+b)
            float z = b[i]; // RNN / 은닉 뉴런의 편향으로 합 초기화
            for (int j = 0; j < F; j++)z += wx[i][j] * x[t][j]; // 행렬 / 현재 입력과 W_x의 내적
            for (int j = 0; j < N; j++)z += wh[i][j] * h[t][j]; // 행렬·RNN / 직전 은닉 상태와 W_h의 내적
            h[t + 1][i] = tanhf(z); // RNN / tanh 활성화 함수로 현재 은닉 상태 계산
        }
        Label y{}; // ML / 네 가지 독립 위험 점수 (가중 학습이므로 보정된 확률은 아님)
        for (int k = 0; k < O; k++) {
            float z = by[k];
            for (int i = 0; i < N; i++)z += wy[k][i] * h[S][i];
            y[k] = sigmoid(z);
        }
        return y;
    }
    Label predict(const Sequence& x)const {
        Trace h; // RNN / 추론 전용 함수
        return forward(x, h);
    }
    float train(const Sample& s, const Label& weights, float lr) { // RNN / BPTT 및 SGD
        Trace h; // RNN / 은닉 상태, 기울기, 손실 초기화
        Label y = forward(s.x, h);
        RNN grad;
        Hidden dh{};
        float loss = 0;
        for (int k = 0; k < O; k++) { // ML / 가중 BCE 손실 및 출력층 미분
            float w = s.y[k] > .5f ? weights[k] : 1; // ML / 희소 양성 클래스의 손실 가중치 선택
            float q = clip(y[k], 1e-6f, 1 - 1e-6f); // 수치해석 / log(0) 방지
            loss -= w * (s.y[k] * logf(q) + (1 - s.y[k]) * logf(1 - q)) / O; // ML / 가중 BCE 손실 및 출력층 미분
            float dz = w * (y[k] - s.y[k]) / O; // 미분 / sigmoid와 BCE 합성 함수의 로짓 기울기
            grad.by[k] = dz; // 미분 / 출력 편향의 기울기
            for (int i = 0; i < N; i++) { // ML / 가중 BCE 손실 및 출력층 미분
                grad.wy[k][i] = dz * h[S][i]; // 행렬·미분 / 출력 가중치의 편미분
                dh[i] += wy[k][i] * dz; // RNN / 출력 오차를 마지막 은닉층으로 전달
            }
        }
        for (int t = S - 1; t >= 0; t--) { // RNN / 시간 역전파로 공유 가중치 기울기 누적
            Hidden prev{};
            for (int i = 0; i < N; i++) {
                float dz = dh[i] * (1 - h[t + 1][i] * h[t + 1][i]); // 미분 / tanh 도함수 1-h^2를 연쇄법칙으로 적용
                grad.b[i] += dz; // RNN / 각 시점의 은닉 편향 기울기 합산
                for (int j = 0; j < F; j++)grad.wx[i][j] += dz * s.x[t][j]; // RNN / 입력 가중치의 시간별 편미분 누적
                for (int j = 0; j < N; j++) { // RNN / 시간 역전파로 공유 가중치 기울기 누적
                    grad.wh[i][j] += dz * h[t][j]; // RNN / 순환 가중치의 시간별 편미분 누적
                    prev[j] += wh[i][j] * dz; // 행렬·RNN / W_h의 전치 행렬에 해당하는 역전파
                }
            }
            dh = prev; // RNN / 이전 시점의 은닉 상태로 기울기 전달
        }
        auto update = [&](float& w, float g) { // 미분·ML / 기울기 클리핑 및 SGD
            w -= lr * clip(g, -1, 1);
            };
        for (int i = 0; i < N; i++) { // 행렬 / 입력 및 순환층 업데이트
            update(b[i], grad.b[i]);
            for (int j = 0; j < F; j++)update(wx[i][j], grad.wx[i][j]);
            for (int j = 0; j < N; j++)update(wh[i][j], grad.wh[i][j]);
        }
        for (int k = 0; k < O; k++) { // ML / 출력층 업데이트
            update(by[k], grad.by[k]);
            for (int i = 0; i < N; i++)update(wy[k][i], grad.wy[k][i]);
        }
        return loss;
    }
    bool save(const string& path)const {
        ofstream f(path); // 파일 입출력 / 학습 가중치 저장
        f.precision(9);
        f << "DJH_RNN_V5B " << F << ' ' << S << ' ' << N << ' ' << O << '\n';
        for (auto row : wx)for (float v : row)f << v << ' ';
        for (auto row : wh)for (float v : row)f << v << ' ';
        for (float v : b)f << v << ' ';
        for (auto row : wy)for (float v : row)f << v << ' ';
        for (float v : by)f << v << ' ';
        for (float v : threshold)f << v << ' ';
        return bool(f);
    }
    bool load(const string& path) { // 파일 입출력 / 모델 규격 검사 및 복원
        ifstream f(path);
        string tag;
        int a, c, d, e;
        if (!(f >> tag >> a >> c >> d >> e) || tag != "DJH_RNN_V5B" || a != F || c != S || d != N || e != O)return false;
        RNN tmp;
        for (auto& row : tmp.wx)for (float& v : row)f >> v;
        for (auto& row : tmp.wh)for (float& v : row)f >> v;
        for (float& v : tmp.b)f >> v;
        for (auto& row : tmp.wy)for (float& v : row)f >> v;
        for (float& v : tmp.by)f >> v;
        for (float& v : tmp.threshold)f >> v;
        if (!f)return false;
        *this = tmp;
        return true;
    }
};
Label baseline(const Features& x) { // ML / 현재 상태 기반 비교 기준 모델
    return { x[3] + (30 * x[2] * x[0] * x[0] + 6 * x[1] - 3) / 100 >= 1 ? 1.f : 0.f,x[7] > .2f && x[5] * 120 < 10 + x[0] * 80 ? 1.f : 0.f,x[9] > .5f && x[1] > .3f && x[0] > .58f ? 1.f : 0.f,x[8] > .2f && x[6] * 200 < 17 + x[0] * 100 ? 1.f : 0.f };
}
vector<Sample> simulate(int episodes, mt19937& g, const string& filename) { // ML / 회차별 자동 플레이 데이터 생성
    vector<Sample> out; // 파일 입출력 / 원본 시계열 기록
    ofstream csv(filename);
    csv << "episode,time,speed,acc,drunk,nausea,energy,wall,hole,approach_wall,approach_hole,run,moving,blocked,vomit,hit,fall,manhole\n";
    for (int ep = 0; ep < episodes; ep++) { // 랜덤 / 난이도와 행동 정책 다양화
        int level = 1 + g() % 3;
        Map m = generate(level, g);
        Player p = reset(m, level);
        vector<Frame> frames;
        Label pending{};
        Input in;
        int target = 0, mode = g() % 4;
        Vector2 waypoint = m.goal;
        if (mode == 2 && !m.holes.empty()) { // ML / 희소한 맨홀 사건을 관측하는 표적 시나리오
            waypoint = m.holes[g() % m.holes.size()]; // 랜덤 / 목표 맨홀 선택
            vector<Vector2> neighbors; // 배열 / 맨홀에 인접한 통로 후보
            for (Vector2 offset : array<Vector2, 4>{{{TILE, 0}, { -TILE,0 }, { 0,TILE }, { 0,-TILE }}}) { // 기하학 / 맨홀 옆 안전한 시작 위치
                Vector2 q{ waypoint.x + offset.x,waypoint.y + offset.y };
                if (!wallAt(m, q) && none_of(m.holes.begin(), m.holes.end(), [&](Vector2 h) {
                    return dist(q, h) < 17;
                    }))neighbors.push_back(q);
            }
            if (!neighbors.empty())p.pos = neighbors[g() % neighbors.size()]; // ML / 희소 사건 접근 실험 초기화
            else mode = 0;
        }
        else if (mode == 2)mode = 0; // 조건문 / 맨홀이 없으면 일반 정책 사용
        for (int tick = 0; tick < 3600; tick++) { // 적분 / 최대 60초 자동 플레이
            float t = tick * DT;
            if (tick % 18 == 0) { // 랜덤 / 무작위, 경로 추종, 위험 접근 정책
                if (mode == 0 || uniform(g) < .35f) {
                    int k = g() % 9;
                    in.x = (k % 3) - 1;
                    in.y = (k / 3) - 1;
                }
                else {
                    if (mode == 1) {
                        while (target + 1 < int(m.route.size()) && dist(p.pos, center(m.route[target])) < 13)target++;
                        waypoint = center(m.route[target]);
                    }
                    Vector2 delta{ waypoint.x - p.pos.x,waypoint.y - p.pos.y };
                    in.x = fabsf(delta.x) > 8 ? (delta.x > 0 ? 1.f : -1.f) : 0;
                    in.y = fabsf(delta.y) > 8 ? (delta.y > 0 ? 1.f : -1.f) : 0;
                }
                in.run = uniform(g) < .65f;
            }
            if (mode == 2) { // ML / 2초 관측 후 맨홀에 접근하는 표적 실험
                if (tick < 132) { // 벡터 / 초기 대기 및 목표 방향 조작
                    in.x = in.y = 0;
                    in.run = false;
                }
                else {
                    Vector2 q{ waypoint.x - p.pos.x,waypoint.y - p.pos.y };
                    in.x = fabsf(q.x) > 3 ? (q.x > 0 ? 1.f : -1.f) : 0;
                    in.y = fabsf(q.y) > 3 ? (q.y > 0 ? 1.f : -1.f) : 0;
                    in.run = false;
                }
            }
            else if (mode == 3 && tick % 18 == 0) { // 랜덤 / 급격한 방향 전환 시나리오
                int d = g() % 4;
                in.x = d == 0 ? 1 : d == 1 ? -1 : 0;
                in.y = d == 2 ? 1 : d == 3 ? -1 : 0;
                in.run = true;
            }
            in.wake = tick % 12 == 0; // ML / 실제 물리 이벤트 집계
            Label e = step(p, m, in, t, DT, g);
            for (int k = 0; k < O; k++)pending[k] = max(pending[k], e[k]);
            if (tick % 6 == 5 || p.dead) { // ML / 10Hz 상태와 이벤트 저장
                Frame f{ features(p,m),pending };
                frames.push_back(f);
                csv << ep << ',' << t;
                for (float v : f.x)csv << ',' << v;
                for (float v : f.event)csv << ',' << v;
                csv << '\n';
                pending = {};
            }
            if (p.dead || dist(p.pos, m.goal) < 20)break; // 게임 구현 / 회차 종료
        }
        for (int j = S - 1; j + 10 < int(frames.size()); j += 3) { // RNN / 최근 2초 입력과 이후 1초 이벤트 정답 (현재 이벤트 제외)
            Sample s;
            for (int i = 0; i < S; i++)s.x[i] = frames[j - S + 1 + i].x;
            for (int a = 1; a <= 10; a++)for (int k = 0; k < O; k++)s.y[k] = max(s.y[k], frames[j + a].event[k]);
            out.push_back(s);
        }
        // 종료 직전 맨홀 사건도 학습: 관측 가능한 미래 구간 내 발생한 양성만 포함
        if (p.dead) { // ML / 추락으로 종료된 구간의 관측 가능한 사건 정답
            int end = int(frames.size()) - 1;
            for (int j = max(S - 1, end - 9); j < end; j += 2) {
                Sample s;
                for (int i = 0; i < S; i++)s.x[i] = frames[j - S + 1 + i].x;
                for (int a = j + 1; a <= end; a++)for (int k = 0; k < O; k++)s.y[k] = max(s.y[k], frames[a].event[k]);
                out.push_back(s);
            }
        }
    }
    return out; // ML / 학습 또는 평가 데이터 반환
}
// 그래프는 외부 라이브러리 없이 SVG로 저장: 브라우저에서 열 수 있다.
// x축은 첫 점 xFirst부터 xStep 간격이며, 눈금은 최대 10개까지 표시한다.
void graph(const string& file, const string& title, const vector<vector<float>>& lines, const vector<string>& names, float ymax,
    const string& xLabel, const string& yLabel, float xFirst = 0, float xStep = 1) { // 데이터 시각화 / 실제 수치의 선 그래프
    ofstream f(file);
    const char* colors[] = { "#dd8746","#4c84bd","#48a477","#ae65b8" };
    f << "<svg xmlns='http://www.w3.org/2000/svg' width='900' height='480' viewBox='0 0 900 480'><rect width='900' height='480' fill='white'/><g font-family='Arial' fill='#253044'><text x='450' y='32' font-size='23' text-anchor='middle'>" << title << "</text>";
    for (int i = 0; i <= 5; i++) { // y축 눈금 (유효숫자 3자리)
        float y = 400 - i * 68;
        f << "<path d='M80 " << y << " H870' stroke='#ddd'/><text x='72' y='" << y + 4 << "' text-anchor='end' font-size='12'>" << TextFormat("%.3g", ymax * i / 5) << "</text>";
    }
    f << "<path d='M80 60 V400 H870' fill='none' stroke='#333'/>"
      << "<text x='22' y='230' font-size='14' text-anchor='middle' transform='rotate(-90 22 230)'>" << yLabel << "</text>";
    size_t points = 0;
    for (auto& l : lines)points = max(points, l.size());
    size_t every = max<size_t>(1, (points + 9) / 10);
    for (size_t i = 0; i < points; i += every) { // x축 눈금
        float x = 80 + 790.f * i / max<size_t>(1, points - 1);
        f << "<path d='M" << x << " 400 V405' stroke='#333'/><text x='" << x << "' y='418' font-size='12' text-anchor='middle'>" << TextFormat("%g", xFirst + xStep * i) << "</text>";
    }
    f << "<text x='475' y='438' font-size='14' text-anchor='middle'>" << xLabel << "</text>";
    for (size_t k = 0; k < lines.size(); k++) { // 데이터 선과 범례
        auto& l = lines[k];
        f << "<polyline fill='none' stroke='" << colors[k % 4] << "' stroke-width='2' points='";
        for (size_t i = 0; i < l.size(); i++)f << 80 + 790.f * i / max<size_t>(1, points - 1) << ',' << 400 - 340 * clip(l[i] / ymax, 0, 1) << ' ';
        f << "'/><rect x='" << 300 + k * 140 << "' y='455' width='14' height='14' fill='" << colors[k % 4] << "'/><text x='" << 320 + k * 140 << "' y='467' font-size='14'>" << names[k] << "</text>";
    }
    f << "</g></svg>";
}
float lossOf(const RNN& model, const vector<Sample>& data) { // ML / 비교 가능한 비가중 BCE 평가
    double loss = 0;
    for (auto& s : data) {
        Label y = model.predict(s.x);
        for (int k = 0; k < O; k++) {
            float q = clip(y[k], 1e-6f, 1 - 1e-6f);
            loss -= s.y[k] * logf(q) + (1 - s.y[k]) * logf(1 - q);
        }
    }
    return float(loss / max<size_t>(1, data.size()) / O);
}
void trainModel() { // ML / 자동 데이터 생성, 회차 분리, 학습 및 최종 평가
    filesystem::create_directories("data"); // 랜덤 / 실험 재현용 고정 시드
    filesystem::create_directories("results");
    mt19937 g(2026);
    cout << "Generating training / validation / test episodes...\n"; // C++ / 진행 안내
    auto train = simulate(120, g, "data/train.csv"), val = simulate(30, g, "data/validation.csv"), test = simulate(40, g, "data/test.csv"); // ML / 서로 다른 회차로 분리하여 데이터 누출 방지
    if (train.empty() || val.empty() || test.empty()) { // ML / 빈 데이터 방지
        cout << "Insufficient data\n";
        return;
    }
    Label weights{}; // ML / 희소 위험 사건 가중치
    for (auto& s : train)for (int k = 0; k < O; k++)weights[k] += s.y[k];
    for (int k = 0; k < O; k++) {
        cout << "Positive samples " << k << ": " << weights[k] << "\n";
        weights[k] = clip((train.size() - weights[k]) / max(1.f, weights[k]), 1, 15);
    }
    RNN model, best; // ML / 모델 초기화 및 인덱스 생성
    model.init(g);
    float bestLoss = 1e9f;
    vector<float> tl, vl;
    vector<size_t> order(train.size());
    iota(order.begin(), order.end(), 0);
    ofstream log("results/loss.csv"); // 파일 입출력 / 실제 학습 손실
    log << "epoch,train_bce,validation_bce\n";
    for (int ep = 0; ep < 18; ep++) { // RNN / SGD 반복 및 검증 손실 기준 최적 모델 선택
        shuffle(order.begin(), order.end(), g);
        for (size_t j : order)model.train(train[j], weights, .008f);
        float a = lossOf(model, train), b = lossOf(model, val);
        tl.push_back(a);
        vl.push_back(b);
        log << ep + 1 << ',' << a << ',' << b << '\n';
        if (b < bestLoss) {
            bestLoss = b;
            best = model;
        }
        cout << "Epoch " << ep + 1 << " / 18  train=" << a << " val=" << b << endl;
    }
    // ML / 검증 데이터에서 위험별 F1이 가장 높은 경고 기준 선택 (테스트 정답은 사용하지 않음)
    vector<Label> vp; // RNN / 검증 점수 계산
    for (auto& s : val)vp.push_back(best.predict(s.x));
    for (int k = 0; k < O; k++) { // ML / 검증 F1 최대화 및 위험별 임계값 선택
        float bestF = -1;
        int positives = 0;
        for (auto& s : val)if (s.y[k] > .5f)positives++;
        if (!positives)continue;
        for (int j = 1; j <= 19; j++) {
            float th = j * .05f;
            int tp = 0, fp = 0, fn = 0;
            for (size_t i = 0; i < val.size(); i++) {
                bool a = vp[i][k] >= th, b = val[i].y[k] > .5f;
                if (a && b)tp++;
                else if (a)fp++;
                else if (b)fn++;
            }
            float f = 2.f * tp / max(1, 2 * tp + fp + fn);
            if (f >= bestF) {
                bestF = f;
                best.threshold[k] = th;
            }
        }
    }
    ofstream thFile("results/thresholds.csv"); // 파일 입출력 / 경고 기준 저장
    thFile << "risk,threshold\n";
    const char* thNames[] = { "vomit","wall","fall","manhole" };
    for (int k = 0; k < O; k++)thFile << thNames[k] << ',' << best.threshold[k] << '\n';
    if (!best.save("results/rnn.txt")) { // 파일 입출력 / 최적 모델 저장
        cout << "Model save failed\n";
        return;
    }
    graph("results/loss.svg", "RNN training and validation BCE", { tl,vl }, { "Train","Validation" }, max(.01f, max(*max_element(tl.begin(), tl.end()), *max_element(vl.begin(), vl.end()))), "Epoch", "Mean BCE loss (unweighted)", 1, 1); // 데이터 시각화 / 학습 곡선
    ofstream metrics("results/metrics.csv"); // ML / 독립 테스트 평가 기록
    metrics << "model,risk,tp,fp,fn,tn,precision,recall,f1\n";
    const char* names[] = { "vomit","wall","fall","manhole" };
    vector<float> f1[2];
    for (int mode = 0; mode < 2; mode++) { // ML / 정밀도 재현율 F1 계산 (동일 테스트 세트)
        int tp[O]{}, fp[O]{}, fn[O]{}, tn[O]{};
        for (auto& s : test) {
            Label y = mode ? best.predict(s.x) : baseline(s.x.back());
            for (int k = 0; k < O; k++) {
                bool pred = y[k] >= (mode ? best.threshold[k] : .5f), truth = s.y[k] > .5f;
                if (pred && truth)tp[k]++;
                else if (pred)fp[k]++;
                else if (truth)fn[k]++;
                else tn[k]++;
            }
        }
        for (int k = 0; k < O; k++) {
            float p = float(tp[k]) / max(1, tp[k] + fp[k]), r = float(tp[k]) / max(1, tp[k] + fn[k]), f = 2 * p * r / max(1e-8f, p + r);
            f1[mode].push_back(f);
            metrics << (mode ? "RNN" : "Baseline") << ',' << names[k] << ',' << tp[k] << ',' << fp[k] << ',' << fn[k] << ',' << tn[k] << ',' << p << ',' << r << ',' << f << '\n';
        }
    }
    ofstream fig("results/f1.svg"); // 데이터 시각화 / 위험별 F1 막대 그래프
    fig << "<svg xmlns='http://www.w3.org/2000/svg' width='850' height='440'><rect width='850' height='440' fill='white'/><g font-family='Arial'><text x='425' y='30' text-anchor='middle' font-size='22'>Held-out test F1 score (40 test episodes)</text>"
        << "<path d='M70 50 V350 H820' fill='none' stroke='#333'/><text x='22' y='200' font-size='14' text-anchor='middle' transform='rotate(-90 22 200)'>F1 score</text>";
    for (int i = 0; i <= 5; i++) { // y축 0~1 눈금
        float y = 350 - i * 60;
        fig << "<path d='M70 " << y << " H820' stroke='#eee'/><text x='62' y='" << y + 4 << "' text-anchor='end' font-size='12'>" << TextFormat("%.1f", i * .2f) << "</text>";
    }
    for (int k = 0; k < O; k++) {
        int x = 110 + k * 180;
        for (int j = 0; j < 2; j++) {
            float h = 300 * f1[j][k];
            fig << "<rect x='" << x + j * 55 << "' y='" << 350 - h << "' width='48' height='" << h << "' fill='" << (j ? "#4c84bd" : "#dd8746") << "'/><text x='" << x + j * 55 + 24 << "' y='" << 345 - h << "' font-size='12' text-anchor='middle'>" << TextFormat("%.3f", f1[j][k]) << "</text>";
        }
        fig << "<text x='" << x + 51 << "' y='372' font-size='14' text-anchor='middle'>" << names[k] << "</text>";
    }
    fig << "<rect x='300' y='400' width='14' height='14' fill='#dd8746'/><text x='320' y='412' font-size='14'>Baseline (rule)</text>"
        << "<rect x='450' y='400' width='14' height='14' fill='#4c84bd'/><text x='470' y='412' font-size='14'>RNN</text></g></svg>";
    cout << "Training complete. See results folder.\n"; // C++ / 학습 종료 안내
}
// ==================== 이동 모델 검증: 취기별 방향 오차 ====================
// 계획서 성공 기준 "취기가 높을수록 이동 방향 오차 증가"를 수치로 확인한다.
// 벽·맨홀이 없는 빈 지도에서 오른쪽(0 rad)으로 걷기만 입력하고, 실제 게임과 같은 step()으로
// 목표 방향(p.angle, 사인파+가우시안 오차)과 실제 속도 방향(atan2(vy, vx))의 오차를 잰다.
// 이론값: 가우시안 오차의 정상 표준편차 sigma = 0.45*drunk(도), 사인파 진폭 A = 0.33*drunk(도),
//         두 성분이 독립이므로 RMS = sqrt(sigma^2 + A^2/2) = 약 0.506*drunk(도).
float wrapAngle(float a) { // 각도를 [-pi, pi]로 정규화
    while (a > PI_)a -= 2 * PI_;
    while (a < -PI_)a += 2 * PI_;
    return a;
}
void measureDrift() {
    filesystem::create_directories("results");
    mt19937 g(2027); // 재현용 고정 시드 (학습 시드와 분리)
    Map open; // grid 전체 0 = 벽 없음, 맨홀 없음
    const Vector2 middle = center((R / 2) * C + C / 2);
    const int trials = 200, warmupTicks = 60, measureTicks = 600; // 회당 1초 예열 + 10초 측정
    const float drunkLevels[] = { 0, 30, 60, 90 }; // 0 = 대조군, 30/60/90 = EASY/NORMAL/HARD 시작 취기
    const char* labels[] = { "SOBER", "EASY", "NORMAL", "HARD" };
    ofstream csv("results/drift.csv");
    csv << "level,drunk,trials,samples,target_rms_deg,target_theory_rms_deg,actual_mean_abs_deg,actual_rms_deg,actual_p95_abs_deg\n";
    vector<float> measured, theory;
    cout << "level   drunk  target_rms  theory  actual_mean|err|  actual_rms  p95\n";
    for (int lv = 0; lv < 4; lv++) {
        double targetSq = 0, actualSq = 0, actualAbs = 0;
        vector<float> absErrors;
        for (int trial = 0; trial < trials; trial++) {
            Player p;
            p.pos = middle;
            Input in;
            in.x = 1; // 항상 오른쪽으로 걷기 (달리기 없음 → 넘어짐 없음)
            float phase = uniform(g) * 10; // 회차마다 사인파 위상을 다르게
            for (int tick = 0; tick < warmupTicks + measureTicks; tick++) {
                p.drunk = drunkLevels[lv]; // 측정 중 취기 고정
                p.nausea = 0; // 구토로 멈추지 않도록 고정
                p.energy = 100;
                p.pos = middle; // 빈 지도 밖으로 나가지 않도록 위치만 되돌림 (속도·오차 상태는 유지)
                step(p, open, in, phase + tick * DT, DT, g);
                if (tick < warmupTicks)continue; // 가우시안 오차가 정상 상태에 도달할 때까지 제외
                float target = wrapAngle(p.angle), actual = wrapAngle(atan2f(p.vel.y, p.vel.x));
                targetSq += target * target;
                actualSq += actual * actual;
                actualAbs += fabsf(actual);
                absErrors.push_back(fabsf(actual));
            }
        }
        const float toDeg = 180 / PI_, n = float(absErrors.size());
        sort(absErrors.begin(), absErrors.end());
        float targetRms = sqrtf(float(targetSq / n)) * toDeg, actualRms = sqrtf(float(actualSq / n)) * toDeg;
        float meanAbs = float(actualAbs / n) * toDeg, p95 = absErrors[size_t(.95f * (n - 1))] * toDeg;
        float sigma = .45f * drunkLevels[lv], amp = .33f * drunkLevels[lv], th = sqrtf(sigma * sigma + amp * amp / 2);
        csv << labels[lv] << ',' << drunkLevels[lv] << ',' << trials << ',' << n << ',' << targetRms << ',' << th << ',' << meanAbs << ',' << actualRms << ',' << p95 << '\n';
        printf("%-7s %5.0f  %10.2f  %6.2f  %16.2f  %10.2f  %5.2f\n", labels[lv], drunkLevels[lv], targetRms, th, meanAbs, actualRms, p95);
        measured.push_back(actualRms);
        theory.push_back(th);
    }
    // 막대 그래프: 취기별 실제 방향 오차 RMS(파랑)와 이론 RMS(주황)
    ofstream fig("results/drift.svg");
    float top = max(1.f, *max_element(theory.begin(), theory.end()) * 1.2f);
    fig << "<svg xmlns='http://www.w3.org/2000/svg' width='850' height='460'><rect width='850' height='460' fill='white'/><g font-family='Arial'>"
        << "<text x='425' y='30' text-anchor='middle' font-size='22'>Heading error vs. drunkenness (200 trials x 10 s each)</text>"
        << "<path d='M80 60 V360 H800' fill='none' stroke='#333'/>"
        << "<text x='25' y='210' font-size='14' transform='rotate(-90 25 210)' text-anchor='middle'>RMS heading error (deg)</text>";
    for (int i = 0; i <= 5; i++) {
        float y = 360 - i * 60;
        fig << "<path d='M80 " << y << " H800' stroke='#eee'/><text x='72' y='" << y + 4 << "' text-anchor='end' font-size='12'>" << int(top * i / 5) << "</text>";
    }
    for (int lv = 0; lv < 4; lv++) {
        int x = 130 + lv * 170;
        float values[] = { measured[lv], theory[lv] };
        for (int j = 0; j < 2; j++) {
            float h = 300 * values[j] / top;
            fig << "<rect x='" << x + j * 55 << "' y='" << 360 - h << "' width='48' height='" << h << "' fill='" << (j ? "#dd8746" : "#4c84bd") << "'/>"
                << "<text x='" << x + j * 55 + 24 << "' y='" << 354 - h << "' font-size='12' text-anchor='middle'>" << TextFormat("%.1f", values[j]) << "</text>";
        }
        fig << "<text x='" << x + 51 << "' y='382' text-anchor='middle' font-size='14'>" << labels[lv] << " (drunk " << int(drunkLevels[lv]) << ")</text>";
    }
    fig << "<rect x='250' y='415' width='14' height='14' fill='#4c84bd'/><text x='270' y='427' font-size='14'>Measured (actual velocity direction)</text>"
        << "<rect x='540' y='415' width='14' height='14' fill='#dd8746'/><text x='560' y='427' font-size='14'>Theory sqrt(sigma^2 + A^2/2)</text></g></svg>";
    cout << "Saved results/drift.csv and results/drift.svg\n";
}
// ==================== 실제 플레이 기록 ====================
struct Record { // 데이터 분석 / 시간별 상태 및 위험 점수
    float t;
    Player p;
    Label risk;
    bool ai;
};
string sessionId() { // 파일 입출력 / 회차 고유 ID
    return to_string(chrono::duration_cast<chrono::milliseconds>(chrono::system_clock::now().time_since_epoch()).count());
}
void savePlay(const string& id, const vector<Record>& records, const Map& m, const Player& p, int level, bool ai, const string& outcome, float time, int tries, float keyTime) { // 파일 입출력 / 실제 플레이 결과 저장
    filesystem::create_directories("results"); // 데이터 분석 / 시계열 파일 및 그래프 데이터
    string prefix = "results/play_" + id;
    ofstream f(prefix + ".csv");
    f << "time,x,y,drunk,nausea,energy,speed,acc,hits,vomits,falls,sleeps,risk_vomit,risk_wall,risk_fall,risk_manhole,ai_warning_enabled\n";
    vector<float> d, n, e;
    for (auto& a : records) { // 데이터 분석 / 실제 기록 저장
        auto& q = a.p;
        f << a.t << ',' << q.pos.x << ',' << q.pos.y << ',' << q.drunk << ',' << q.nausea << ',' << q.energy << ',' << hypotf(q.vel.x, q.vel.y) << ',' << q.acc << ',' << q.hits << ',' << q.vomits << ',' << q.falls << ',' << q.sleeps;
        for (float x : a.risk)f << ',' << x;
        f << ',' << a.ai << '\n';
        d.push_back(q.drunk);
        n.push_back(q.nausea);
        e.push_back(q.energy);
    }
    bool exists = filesystem::exists("results/summary.csv"); // 데이터 분석 / 회차별 비교용 요약
    ofstream summary("results/summary.csv", ios::app);
    if (!exists)summary << "session,level,ai_at_start,outcome,time,distance,hits,vomits,falls,sleeps,key_attempts,key_time\n";
    summary << id << ',' << level << ',' << ai << ',' << outcome << ',' << time << ',' << p.distance << ',' << p.hits << ',' << p.vomits << ',' << p.falls << ',' << p.sleeps << ',' << tries << ',' << keyTime << '\n';
    graph(prefix + "_status.svg", "Player status (approximately 10 Hz)", { d,n,e }, { "Drunk","Nausea","Energy" }, 100, "Record index (about 10 records per second)", "Value (%)"); // 데이터 시각화 / 상태 변화 그래프
    ofstream path(prefix + "_path.svg"); // 데이터 시각화 / 지도와 이동 경로 그래프
    path << "<svg xmlns='http://www.w3.org/2000/svg' width='900' height='700'><rect width='900' height='700' fill='#858f96'/><text x='30' y='40' font-size='24' fill='white'>Actual walking path</text>";
    for (auto w : m.walls)path << "<rect x='" << w.x << "' y='" << w.y << "' width='" << w.width << "' height='" << w.height << "' fill='#37495d'/>";
    for (auto h : m.holes)path << "<circle cx='" << h.x << "' cy='" << h.y << "' r='15' fill='#111'/>";
    path << "<polyline fill='none' stroke='#ffdb65' stroke-width='3' points='";
    for (auto& a : records)path << a.p.pos.x << ',' << a.p.pos.y << ' ';
    path << "'/><circle cx='" << m.start.x << "' cy='" << m.start.y << "' r='9' fill='lime'/><circle cx='" << m.goal.x << "' cy='" << m.goal.y << "' r='9' fill='orange'/></svg>";
    ofstream ev(prefix + "_events.svg"); // 데이터 시각화 / 이벤트 횟수 그래프
    int values[] = { p.hits,p.vomits,p.falls,p.sleeps };
    const char* names[] = { "Wall","Vomit","Fall","Sleep" };
    int top = max(1, *max_element(values, values + 4));
    ev << "<svg xmlns='http://www.w3.org/2000/svg' width='800' height='440'><rect width='800' height='440' fill='white'/><g font-family='Arial'><text x='400' y='30' text-anchor='middle' font-size='22'>Play event counts</text>";
    for (int k = 0; k < 4; k++) {
        float h = 300.f * values[k] / top;
        int x = 80 + k * 185;
        ev << "<rect x='" << x << "' y='" << 360 - h << "' width='90' height='" << h << "' fill='#527fa4'/><text x='" << x + 35 << "' y='" << 350 - h << "'>" << values[k] << "</text><text x='" << x + 20 << "' y='385'>" << names[k] << "</text>";
    }
    ev << "</g></svg>";
}
// ==================== 그래픽 및 UI ====================
const char* KTITLE = u8"\uc8fc\uc815\ubc45\uc774 \uc9d1 \ubcf4\ub0b4\uae30"; // UTF-8 / 한글 게임 제목
Font koreanFont{}; // 게임 구현 / 선택적 한글 폰트
bool koreanLoaded = false;
Texture2D characterTexture{};
bool characterLoaded = false;
// 캐릭터 PNG를 GPU 텍스처로 읽는다. 파일이 없으면 characterLoaded=false로 두고 도형 캐릭터로 대체한다.
void loadCharacter() {
    const char* path = "assets/kurimanju.png";
    if (!FileExists(path)) {
        TraceLog(LOG_WARNING, "Character asset missing: %s (using fallback)", path);
        return;
    }
    Image sprite = LoadImage(path);
    if (!sprite.data) return;
    ImageAlphaCrop(&sprite, .05f); // 알파 5% 미만인 투명 여백 제거
    characterTexture = LoadTextureFromImage(sprite);
    UnloadImage(sprite); // CPU 쪽 이미지 메모리는 텍스처 생성 후 해제
    characterLoaded = characterTexture.id != 0;
    if (characterLoaded) SetTextureFilter(characterTexture, TEXTURE_FILTER_BILINEAR);
}
void loadTitleFont() { // 폰트 / Windows 맑은 고딕에서 제목에 쓰는 한글 글리프만 로드
    int codepoints[] = { 32,44592,45236,48197,48372,51060,51221,51452,51665 };
    if (FileExists("C:/Windows/Fonts/malgun.ttf")) {
        koreanFont = LoadFontEx("C:/Windows/Fonts/malgun.ttf", 48, codepoints, sizeof(codepoints) / sizeof(int));
        koreanLoaded = koreanFont.texture.id != 0 && koreanFont.texture.id != GetFontDefault().texture.id;
    }
}
void titleDraw(int x, int y, int size, bool centeredTitle) { // 게임 구현 / 한글 제목 및 영어 대체 출력
    if (koreanLoaded) {
        Vector2 dim = MeasureTextEx(koreanFont, KTITLE, float(size), 1);
        DrawTextEx(koreanFont, KTITLE, { centeredTitle ? (W - dim.x) / 2 : float(x),float(y) }, float(size), 1, GOLD);
    }
    else {
        const char* text = "DRUNK JOURNEY HOME";
        DrawText(text, centeredTitle ? (W - MeasureText(text, size)) / 2 : x, y, size, GOLD);
    }
}
Vector2 rotate(Vector2 p, float a) { // 행렬 / 2차원 회전 행렬 직접 계산
    return { p.x * cosf(a) - p.y * sinf(a),p.x * sinf(a) + p.y * cosf(a) };
}
void centered(const char* s, int y, int size, Color c = WHITE) { // 좌표 / 텍스트 중앙 정렬
    DrawText(s, (W - MeasureText(s, size)) / 2, y, size, c);
}
void holeDraw(Vector2 h, float r = 15) { // RGB / 열린 맨홀과 뚜껑
    DrawCircleV(h, r + 4, DARKGRAY);
    DrawCircleV(h, r + 1, LIGHTGRAY);
    DrawCircleV(h, r - 1, { 12,15,20,255 });
    DrawCircleV({ h.x + r * .65f,h.y + r }, r * .45f, GRAY);
    DrawLineEx({ h.x,h.y + r }, { h.x + r,h.y + r }, 2, DARKGRAY);
}
void mapDraw(const Map& m) { // RGB / 지도 그리기
    for (int r = 0; r < R; r++)for (int c = 0; c < C; c++) { // 배열·RGB / 건물과 골목 타일
        int x = MX + c * TILE, y = MY + r * TILE;
        if (m.grid[r][c]) {
            DrawRectangle(x, y, TILE, TILE, { 55,73,91,255 });
            DrawRectangleLines(x, y, TILE, TILE, { 85,105,125,255 });
            DrawRectangle(x + 8, y + 8, 10, 12, { 220,185,115,255 });
            DrawRectangle(x + 25, y + 8, 10, 12, { 170,180,185,255 });
        }
        else {
            DrawRectangle(x, y, TILE, TILE, { 123,132,137,255 });
            DrawRectangleLines(x, y, TILE, TILE, { 116,124,129,255 });
        }
    }
    for (auto h : m.holes)holeDraw(h); // 반복문 / 맨홀 출력
    DrawCircleV(m.start, 15, Fade(GREEN, .6f)); // RGB / 출발점
    DrawText("START", int(m.start.x - 18), int(m.start.y + 14), 10, WHITE);
    auto h = m.goal; // 기하학·RGB / 집과 현관
    DrawRectangle(int(h.x - 15), int(h.y - 15), 30, 30, BEIGE);
    DrawTriangle({ h.x - 18,h.y - 12 }, { h.x,h.y - 25 }, { h.x + 18,h.y - 12 }, MAROON);
    DrawRectangle(int(h.x - 4), int(h.y), 9, 15, BROWN);
    DrawText("HOME", int(h.x - 16), int(h.y - 36), 12, GOLD);
}
const char* message(const Player& p) { // 게임 구현 / 상태별 대사
    if (p.dead)return "AAAAAH!";
    if (p.vomit > 0)return "UWEK!!!";
    if (p.fall > 0)return "The Earth moved!";
    if (p.sleep)return "Five more minutes...";
    if (p.hit > 0)return "The wall moved!";
    if (p.nausea >= 80)return "Oh... wait...";
    if (p.energy < 20)return "I need a break...";
    if (p.idle > p.sleepLimit - 3)return "So sleepy...";
    if (p.run)return "Let's run!";
    return "I am not drunk!";
}
void playerDraw(const Player& p, float t, float s = .65f) { // 그래픽 / 캐릭터 및 소주병 애니메이션
    float a = p.drunk * .003f * sinf(t * 7); // 사인파·행렬 / 상태별 몸 회전
    if (p.sleep || p.fall > 0)a = PI_ / 2;
    else if (p.vomit > 0)a = PI_ / 5;
    auto point = [&](float x, float y) { // 행렬 / 지역 좌표의 확대 및 회전
        Vector2 q = rotate({ x * s,y * s }, a);
        return Vector2{ p.pos.x + q.x,p.pos.y + q.y };
        };
    auto circle = [&](float x, float y, float r, Color c) { // RGB / 회전된 원 출력
        DrawCircleV(point(x, y), r * s, c);
        };
    auto rect = [&](float x, float y, float w, float h, Color c) { // 행렬 / 회전된 사각형
        Vector2 q = point(x, y);
        DrawRectanglePro({ q.x,q.y,w * s,h * s }, { w * s / 2,h * s / 2 }, a * 180 / PI_, c);
        };
    DrawEllipse(int(p.pos.x), int(p.pos.y + 18 * s), 18 * s, 6 * s, Fade(BLACK, .3f)); // RGB / 그림자
    if (characterLoaded) { // 이미지 캐릭터: 사인파 들썩임 + 상태별 회전 + 충돌 시 붉은 색조
        const float bounce = p.moving && !p.sleep && p.fall <= 0 && p.vomit <= 0
            ? fabsf(sinf(t * (p.run ? 16.f : 8.f))) * 2.5f * s : 0.f;
        const float height = 52.f * s;
        const float width = height * float(characterTexture.width) / float(characterTexture.height);
        Color tint = p.hit > 0 ? Color{ 255,205,205,255 } : WHITE;
        DrawTexturePro(characterTexture,
            { 0, 0, float(characterTexture.width), float(characterTexture.height) },
            { p.pos.x, p.pos.y - bounce, width, height },
            { width / 2, height / 2 }, a * 180 / PI_, tint);
    }
    else { // 이미지가 없을 때의 도형 캐릭터
        float leg = p.moving ? 4 * sinf(t * (p.run ? 16 : 8)) : 0; // 사인파 / 반대 위상 걸음
        circle(-6, 19 + leg, 5, DARKBLUE);
        circle(6, 19 - leg, 5, DARKBLUE);
        rect(0, 7, 24, 24, SKYBLUE); // 사인파·행렬 / 몸통과 팔
        Vector2 hand = point(25, 5 + (p.moving ? 3 * sinf(t * 9) : 0));
        DrawLineEx(point(10, 4), hand, 8 * s, SKYBLUE);
        float ba = a + .3f + (p.sleep ? -.6f : sinf(t * 6) * (p.run ? .5f : .2f)); // 사인파 / 술병 흔들림
        auto bottle = [&](float y, float w, float h, Color c) { // 행렬 / 술병 구성 요소 회전
            Vector2 q = rotate({ 0,y * s }, ba);
            DrawRectanglePro({ hand.x + q.x,hand.y + q.y,w * s,h * s }, { w * s / 2,h * s / 2 }, ba * 180 / PI_, c);
            };
        bottle(-5, 12, 20, { 35,115,60,255 }); // RGB / 소주병과 손
        bottle(-18, 6, 12, { 65,145,85,255 });
        bottle(-22, 8, 5, LIGHTGRAY);
        bottle(-5, 12, 8, RAYWHITE);
        DrawCircleV(hand, 5 * s, BEIGE);
        circle(-15, 8, 5, BEIGE);
        Color face = p.nausea >= 75 || p.vomit > 0 ? Color{ 190,205,155,255 } : BEIGE; // RGB / 메스꺼움에 따른 얼굴 변화
        circle(0, -10, 15, face);
        circle(0, -21, 11, DARKBROWN);
        circle(-8, -20, 5, DARKBROWN);
        circle(7, -22, 5, DARKBROWN);
        circle(-9, -7, 4, Fade(RED, p.drunk / 100)); // RGB / 취기별 홍조
        circle(9, -7, 4, Fade(RED, p.drunk / 100));
        for (int i : {-1, 1}) { // 행렬 / 상태별 눈 모양
            float x = i * 6.f;
            if (p.hit > 0 || p.fall > 0) {
                DrawLineEx(point(x - 3, -15), point(x + 3, -9), 2 * s, BLACK);
                DrawLineEx(point(x - 3, -9), point(x + 3, -15), 2 * s, BLACK);
            }
            else if (p.sleep || p.drunk > 70)DrawLineEx(point(x - 3, -12), point(x + 3, -12), 2 * s, BLACK);
            else circle(x, -13, 2, BLACK);
        }
        circle(0, -4, p.nausea >= 75 || p.vomit > 0 ? 4 : 2, MAROON); // RGB / 입 크기 변화
    }
    if (p.vomit > 0) { // 그래픽 / 구토 입자: 위치 = (30u, 45u^2)의 포물선 궤적
        Vector2 mouth = point(0, characterLoaded ? 5.f : -4.f); // 스프라이트 입 위치
        for (int i = 0; i < 8; i++) {
            float u = fmodf(3 - p.vomit + i * .1f, .8f);
            DrawCircleV({ mouth.x + 30 * u * s,mouth.y + 45 * u * u * s }, 3 * s, LIME);
        }
        DrawEllipse(int(p.pos.x + 25 * s), int(p.pos.y + 25 * s), 12 * s, 5 * s, DARKGREEN);
    }
    if ((p.drunk >= 50 || p.hit > 0 || p.fall > 0) && !p.sleep)for (int i = 0; i < 3; i++) { // 사인파 / 머리 위 회전하는 별
        float q = t * 3 + i * 2 * PI_ / 3;
        DrawCircleV({ p.pos.x + 24 * s * cosf(q),p.pos.y - 31 * s + 7 * s * sinf(q) }, 3 * s, GOLD);
    }
    if (p.sleep) { // 게임 구현 / 수면 진행도
        DrawText("Zzz...", int(p.pos.x + 15), int(p.pos.y - 30), 16, SKYBLUE);
        DrawText(TextFormat("SPACE %d/5", p.wakes), int(p.pos.x - 35), int(p.pos.y + 30), 13, WHITE);
    }
    if (s > .3f) { // 게임 구현 / 상태별 말풍선
        const char* msg = message(p);
        int tw = MeasureText(msg, 12);
        float x = clip(p.pos.x - tw / 2.f - 5, 2, W - tw - 12.f), y = max(100.f, p.pos.y - 55 * s);
        DrawRectangleRounded({ x,y,float(tw + 10),18 }, .4f, 5, RAYWHITE);
        DrawText(msg, int(x + 5), int(y + 3), 12, BLACK);
    }
}
void gauge(int x, const char* label, float value, Color c) { // 데이터 시각화 / 상태 게이지
    DrawText(TextFormat("%s: %.0f%%", label, value), x, 30, 14, WHITE);
    DrawRectangle(x, 49, 145, 11, DARKGRAY);
    DrawRectangle(x, 49, int(145 * value / 100), 11, c);
}
void hud(const Player& p, float t, bool fx, bool ai, bool loaded, const Label& risk, const Label& threshold, bool ready) { // 게임 구현 / 고정 상태 UI 및 AI 경고
    DrawRectangle(0, 0, W, 100, { 20,30,44,255 }); // RGB / 기본 상태 표시
    titleDraw(15, 5, 19, false);
    gauge(15, "DRUNK", p.drunk, ORANGE);
    gauge(175, "NAUSEA", p.nausea, LIME);
    gauge(335, "ENERGY", p.energy, SKYBLUE);
    DrawText(TextFormat("TIME %.1fs  HITS %d  VOMIT %d", t, p.hits, p.vomits), 500, 8, 15, WHITE); // 데이터 분석 / 기록 및 옵션
    DrawText(TextFormat("FALL %d  SLEEP %d", p.falls, p.sleeps), 500, 30, 15, WHITE);
    DrawText(TextFormat("V:FX %s  A:AI %s  P:PATH  R:RESET", fx ? "ON" : "OFF", ai ? "ON" : "OFF"), 500, 50, 12, LIGHTGRAY);
    if (!loaded)DrawText("AI: no trained model (press T in menu)", 15, 75, 15, GRAY); // RNN / 네 위험 점수, 검증에서 선택한 임계값 이상 주황색 경고
    else if (!ai)DrawText("AI warning OFF", 15, 75, 15, GRAY);
    else if (!ready)DrawText("AI: collecting 2 seconds of movement...", 15, 75, 15, SKYBLUE);
    else {
        const char* n[] = { "VOMIT","WALL","FALL","MANHOLE" };
        for (int k = 0; k < O; k++)DrawText(TextFormat("%s: %.0f%%", n[k], risk[k] * 100), 15 + k * 218, 75, 15, risk[k] >= threshold[k] ? ORANGE : LIGHTGRAY);
    }
}
Vector2 sceneDraw(RenderTexture2D scene, RenderTexture2D blur, const Player& p, float t, bool fx) { // 이미지 처리 / 원본 화면 왜곡 및 복시
    Texture2D tex = fx && p.drunk >= 70 ? blur.texture : scene.texture; // 이미지 처리 / 텍스처 상하 반전 보정
    Rectangle src{ 0,0,float(tex.width),-float(tex.height) };
    if (!fx) { // 게임 구현 / 효과 해제 시 원본 출력
        DrawTexturePro(tex, src, { 0,0,float(W),float(H) }, { 0,0 }, 0, WHITE);
        return p.pos; // 좌표 / 효과 해제 시 원래 캐릭터 위치 반환
    }
    float d = p.drunk / 100, x = 5 * d * sinf(t * 8), y = 3 * d * cosf(t * 6), a = 2 * d * sinf(t * 2.5f); // 사인파 / 화면 진동 및 회전
    if (p.vomit > 0) { // 사인파 / 구토 및 충돌 진동
        float decay = expf(-(3 - p.vomit) * 1.3f);
        x += 10 * decay * sinf(t * 34);
        y += 7 * decay * cosf(t * 31);
    }
    if (p.hit > 0)x += 5 * sinf(t * 30);
    // 지도 가장자리가 잘리지 않도록 확대 대신 0.97배 축소를 사용한다.
    float z = .97f; // 행렬 / 화면 중앙 회전 및 확대축소
    Rectangle dest{ W / 2.f + x,H / 2.f + y,W * z,H * z };
    Vector2 origin{ W * z / 2,H * z / 2 };
    DrawTexturePro(tex, src, dest, origin, a, WHITE);
    if (p.drunk >= 50) { // 이미지 합성 / 반투명 복시
        float strength = clip((p.drunk - 50) / 50, 0, 1);
        dest.x += 12 * strength + 3 * sinf(t * 4);
        dest.y += 4 * strength;
        DrawTexturePro(tex, src, dest, origin, a, Fade(WHITE, .28f * strength));
    }
    Vector2 local{ (p.pos.x - W / 2.f) * z,(p.pos.y - H / 2.f) * z }; // 행렬 / 지도와 동일한 확대축소 및 중심 이동
    Vector2 rotated = rotate(local, a * PI_ / 180.f); // 행렬 / 지도와 동일한 회전 적용
    return { W / 2.f + x + rotated.x,H / 2.f + y + rotated.y }; // 좌표 / 왜곡된 지도 위 캐릭터의 표시 위치 반환
}
struct KeyGame { // 게임 모델 / 열쇠 상태
    Vector2 base{ 300,350 }, tip{ 300,350 }, hole{ 570,330 }, noise{};
    float t = 0, angle = 0, feedback = 0;
    int tries = 0;
    bool success = false;
};
void keyStep(KeyGame& k, Player& p, Input in, bool insert, float dt) { // 게임 구현 / 방향키 기반 열쇠 이동
    k.t += dt; // 적분 / 시간과 정밀 이동 속력
    k.feedback = max(0.f, k.feedback - dt);
    float length = hypotf(in.x, in.y), speed = in.run ? 60.f : 160.f;
    if (length > 0) { // 벡터·적분 / 대각선 정규화 및 위치 갱신
        k.base.x = clip(k.base.x + in.x / length * speed * dt, 165, W - 40);
        k.base.y = clip(k.base.y + in.y / length * speed * dt, 110, H - 60);
    }
    float d = p.drunk / 100, rho = expf(-dt / .18f), sigma = 12 * d; // 랜덤 / 취기별 가우시안 표준편차
    k.noise.x = rho * k.noise.x + sqrtf(1 - rho * rho) * sigma * myGauss(gameRng); // 랜덤 / 상관 노이즈
    k.noise.y = rho * k.noise.y + sqrtf(1 - rho * rho) * sigma * myGauss(gameRng);
    k.tip = { clip(k.base.x + 20 * d * sinf(k.t * 7) + k.noise.x,165,W - 20),clip(k.base.y + 20 * d * cosf(k.t * 5) + k.noise.y,90,H - 40) }; // 사인파·행렬 / 실제 열쇠 끝 및 회전
    k.angle = d * .3f * sinf(k.t * 6);
    if (insert) { // 기하학 / 삽입 판정 및 실패 페널티
        k.tries++;
        if (dist(k.tip, k.hole) <= 23 - 8 * d)k.success = true;
        else {
            k.feedback = .7f;
            p.nausea = clip(p.nausea + 3);
            if (p.nausea >= 100) {
                p.vomits++;
                p.nausea = 55;
                p.energy = clip(p.energy - 15);
            }
        }
    }
}
void keyDraw(const KeyGame& k, const Player& p) { // RGB / 현관 미니게임 화면
    ClearBackground({ 35,32,32,255 }); // RGB / 현관문과 나무결
    DrawRectangle(150, 85, 600, 615, { 70,48,35,255 });
    DrawRectangle(170, 100, 560, 600, { 135,95,65,255 });
    DrawRectangleLinesEx({ 195,125,510,540 }, 5, { 100,65,45,255 });
    for (int i = 0; i < 14; i++)DrawLine(205 + i * 35, 135, 205 + i * 35, 655, Fade(DARKBROWN, .25f));
    DrawRectangleRounded({ k.hole.x - 45,k.hole.y - 65,90,155 }, .25f, 8, { 195,165,105,255 }); // 기하학 / 잠금장치와 허용 범위
    DrawCircleV({ k.hole.x,k.hole.y - 6 }, 15, BLACK);
    DrawRectangle(int(k.hole.x - 7), int(k.hole.y - 5), 14, 27, BLACK);
    DrawCircleLines(int(k.hole.x), int(k.hole.y), 23 - 8 * p.drunk / 100, GREEN);
    DrawRectangleRounded({ k.hole.x - 125,k.hole.y + 65,155,20 }, .5f, 6, LIGHTGRAY);
    auto point = [&](float x, float y) { // 행렬 / 열쇠 회전 좌표
        auto q = rotate({ x,y }, k.angle);
        return Vector2{ k.tip.x + q.x,k.tip.y + q.y };
        };
    auto shaft = point(-60, 0); // 행렬·RGB / 열쇠 모양과 실제 끝 표시
    DrawRectanglePro({ shaft.x,shaft.y,120,15 }, { 60,7.5f }, k.angle * 180 / PI_, GOLD);
    auto handle = point(-130, 0);
    DrawCircleV(handle, 30, GOLD);
    DrawCircleV(handle, 13, { 100,75,55,255 });
    for (int i = 0; i < 3; i++) {
        auto q = point(-10 - i * 17, 12);
        DrawRectanglePro({ q.x,q.y,10,12 }, { 5,6 }, k.angle * 180 / PI_, GOLD);
    }
    DrawCircleV(k.tip, 3, RED);
    DrawRectangle(0, 0, W, 85, { 20,30,44,255 }); // 게임 구현 / 키보드 조작 및 기록 안내
    centered("ONE LAST CHALLENGE", 10, 30, GOLD);
    centered("ARROWS: MOVE  SHIFT: PRECISION  SPACE: INSERT", 50, 18);
    DrawText(TextFormat("ATTEMPTS: %d", k.tries), 20, 110, 20, WHITE);
    DrawText(TextFormat("DRUNK: %.0f%%", p.drunk), 20, 140, 20, ORANGE);
    DrawText(TextFormat("NAUSEA: %.0f%%", p.nausea), 20, 170, 16, LIME);
    if (k.feedback > 0)centered("WRONG! TRY AGAIN!", 580, 30, RED);
}
Input keyboard() { // 게임 구현 / 공통 입력 벡터
    return { float(IsKeyDown(KEY_RIGHT)) - float(IsKeyDown(KEY_LEFT)),float(IsKeyDown(KEY_DOWN)) - float(IsKeyDown(KEY_UP)),IsKeyDown(KEY_LEFT_SHIFT) || IsKeyDown(KEY_RIGHT_SHIFT),IsKeyPressed(KEY_SPACE) };
}
// ==================== 화면 구성 (게임과 자동 캡처가 공통으로 사용) ====================
// 지도(+선택 시 이동 경로)를 scene 텍스처에 그리고, 취기 70 이상이면 1/3 해상도 blur 텍스처도 만든다.
void renderScene(RenderTexture2D scene, RenderTexture2D blur, const Map& m, const vector<Record>& records, bool showPath, bool makeBlur) {
    BeginTextureMode(scene);
    ClearBackground({ 95,103,110,255 });
    mapDraw(m);
    if (showPath)for (size_t i = 1; i < records.size(); i++)DrawLineV(records[i - 1].p.pos, records[i].p.pos, Fade(YELLOW, .55f));
    EndTextureMode();
    if (makeBlur) { // 해상도를 1/3로 줄였다가 bilinear로 늘려 시야 흐림 표현
        BeginTextureMode(blur);
        ClearBackground(BLACK);
        DrawTexturePro(scene.texture, { 0,0,float(W),-float(H) }, { 0,0,float(blur.texture.width),float(blur.texture.height) }, { 0,0 }, 0, WHITE);
        EndTextureMode();
    }
}
// 골목 화면 한 장: 왜곡된 지도 + 캐릭터 + 상단 HUD
void drawStreet(RenderTexture2D scene, RenderTexture2D blur, const Player& p, float time, float animTime, bool fx, bool showPlayer, float playerScale,
    bool ai, bool loaded, const Label& risk, const Label& threshold, bool ready) {
    Vector2 displayPos = sceneDraw(scene, blur, p, time, fx);
    Player visible = p; // 물리 상태는 그대로 두고 화면 표시 위치만 지도 왜곡에 맞춘 복사본
    visible.pos = displayPos;
    if (showPlayer)playerDraw(visible, animTime, playerScale);
    hud(p, time, fx, ai, loaded, risk, threshold, ready);
}
void drawMenu(bool loaded, float t) {
    DrawRectangle(0, 0, W, H, Fade(BLACK, .88f));
    titleDraw(0, 85, 45, true);
    Player preview;
    preview.pos = { W / 2.f,240 };
    preview.drunk = 90;
    playerDraw(preview, t, 1.8f);
    centered("Can you make it home?", 310, 25);
    centered("1. EASY", 370, 30, GREEN);
    centered("2. NORMAL", 415, 30, YELLOW);
    centered("3. HARD", 460, 30, RED);
    centered("ARROWS: MOVE   SHIFT: RUN   SPACE x5: WAKE", 525, 18);
    centered("V: VISUAL FX   A: AI WARNING   P: PATH", 555, 18);
    centered(loaded ? "RNN LOADED - T: RETRAIN" : "T: TRAIN RNN MODEL", 590, 18, loaded ? GREEN : ORANGE);
    centered("WATCH OUT FOR OPEN MANHOLES!", 635, 20, ORANGE);
}
void drawResult(bool clear, const Player& p, float time, const KeyGame& key) {
    DrawRectangle(0, 0, W, H, Fade(BLACK, .9f));
    centered(clear ? "HOME SWEET HOME!" : "GAME OVER", 75, 48, clear ? GOLD : RED);
    centered(clear ? "I will never drink again!" : p.dead ? "You fell into a manhole!" : "Time is up!", 145, 25);
    centered(TextFormat("TIME: %.1fs   DISTANCE: %.1f px", time, p.distance), 220, 23);
    centered(TextFormat("WALL HITS: %d   VOMIT: %d", p.hits, p.vomits), 270, 23);
    centered(TextFormat("FALL: %d   SLEEP: %d", p.falls, p.sleeps), 320, 23);
    centered(TextFormat("KEY ATTEMPTS: %d   KEY TIME: %.1fs", key.tries, key.t), 370, 23, GOLD);
    centered("Records and graphs saved in results/", 450, 20, SKYBLUE);
    centered("PRESS R FOR A NEW MAP", 570, 25);
}
// ==================== 명령행 보조 모드 ====================
// --self-test: 미로 100개의 안전 경로·맨홀 위치, RNN 학습 방향을 검사한다. 0이면 통과.
int runSelfTest() {
    mt19937 g(123);
    for (int i = 0; i < 100; i++) {
        Map m = generate(1 + i % 3, g);
        if (m.route.empty() || wallAt(m, m.start) || wallAt(m, m.goal))return 1; // 경로 없음 또는 출발·도착이 벽
        for (auto h : m.holes)for (int j : m.route)if (dist(h, center(j)) < 17)return 2; // 안전 경로 위 맨홀
    }
    RNN model;
    model.init(g);
    Sample s;
    s.y = { 1,0,1,0 };
    Label w{ 1,1,1,1 };
    float before = model.predict(s.x)[0];
    for (int i = 0; i < 100; i++)model.train(s, w, .01f);
    if (model.predict(s.x)[0] <= before)return 3; // 정답 1인 출력이 커지지 않으면 역전파 오류
    cout << "Map and RNN smoke tests passed\n";
    return 0;
}
// 화면 저장용: 창 대신 W x H 오프스크린 텍스처에 한 프레임을 그린 뒤 PNG로 내보낸다 (숨김 창에서도 동작).
RenderTexture2D shotTarget{};
void beginShot() {
    if (shotTarget.id == 0)shotTarget = LoadRenderTexture(W, H);
    BeginTextureMode(shotTarget);
}
void endShot(const string& path) {
    EndTextureMode();
    Image shot = LoadImageFromTexture(shotTarget.texture);
    ImageFlipVertical(&shot); // OpenGL 텍스처는 위아래가 뒤집혀 있음
    ExportImage(shot, path.c_str());
    UnloadImage(shot);
    cout << "Saved " << path << "\n";
}
// --preview-character: 캐릭터의 상태별 모습을 한 장으로 저장 (창을 띄운 뒤 호출)
int previewCharacterStates(const string& out) {
    if (!characterLoaded)return 4;
    const char* names[] = { "IDLE", "WALK", "HIT", "VOMIT", "FALL", "SLEEP" };
    beginShot();
    ClearBackground({ 55,73,91,255 });
    DrawText("CHARACTER STATES / actual game renderer", 30, 30, 24, WHITE);
    for (int i = 0; i < 6; ++i) {
        Player sample;
        sample.pos = { 150.f + (i % 3) * 300.f, 210.f + (i / 3) * 290.f };
        sample.moving = i == 1;
        sample.hit = i == 2 ? 1.f : 0.f;
        sample.vomit = i == 3 ? 2.f : 0.f;
        sample.fall = i == 4 ? 1.f : 0.f;
        sample.sleep = i == 5;
        playerDraw(sample, 1.f, 2.f);
        DrawText(names[i], int(sample.pos.x - 50), int(sample.pos.y + 85), 23, WHITE);
    }
    endShot(out);
    return 0;
}
// 자동 조작: BFS 안전 경로의 칸 중심을 차례로 목표로 삼아 걷는다 (자동 시뮬레이션의 경로 추종 정책과 같은 방식).
Input followRoute(const Map& m, const Player& p, int& target) {
    while (target + 1 < int(m.route.size()) && dist(p.pos, center(m.route[target])) < 13)target++;
    Vector2 goal = center(m.route[target]);
    Vector2 delta{ goal.x - p.pos.x,goal.y - p.pos.y };
    Input in;
    in.x = fabsf(delta.x) > 8 ? (delta.x > 0 ? 1.f : -1.f) : 0;
    in.y = fabsf(delta.y) > 8 ? (delta.y > 0 ? 1.f : -1.f) : 0;
    in.wake = true; // 잠들면 바로 깨우기
    return in;
}
// --capture: 자동 조작으로 실제 게임 렌더러의 화면을 저장한다 (기록 파일은 남기지 않음).
// 01 메뉴, 02 NORMAL 플레이 중 AI 경고, 03 HARD 화면 효과, 04 이동 경로 표시, 05 열쇠 미니게임, 06 결과 화면
int captureScreens(const string& dir) {
    filesystem::create_directories(dir);
    RenderTexture2D scene = LoadRenderTexture(W, H), blur = LoadRenderTexture(W / 3, H / 3);
    SetTextureFilter(scene.texture, TEXTURE_FILTER_BILINEAR);
    SetTextureFilter(blur.texture, TEXTURE_FILTER_BILINEAR);
    RNN model;
    bool loaded = model.load("results/rnn.txt");
    for (int level : {2, 3}) {
        mt19937 g(level == 2 ? 11 : 5); // 재현 가능한 고정 시드
        Map m = generate(level, g);
        Player p = reset(m, level);
        KeyGame key;
        vector<Record> records;
        Sequence history{};
        Label risk{ -1,-1,-1,-1 };
        int samples = 0, target = 0;
        float time = 0;
        bool warned = false, arrived = false;
        if (level == 2) { // 01 메뉴 화면
            renderScene(scene, blur, m, records, false, false);
            beginShot();
            ClearBackground(BLACK);
            drawStreet(scene, blur, p, 0, 0, false, true, .65f, loaded, loaded, risk, model.threshold, false);
            drawMenu(loaded, 1.f);
            endShot(dir + "/01_menu.png");
        }
        for (int tick = 1; tick <= 60 * 150 && !p.dead; tick++) { // 최대 150초
            time += DT;
            step(p, m, followRoute(m, p, target), time, DT, g);
            if (tick % 6 == 0) { // 게임과 같은 10Hz RNN 입력 갱신
                for (int i = 0; i < S - 1; i++)history[i] = history[i + 1];
                history[S - 1] = features(p, m);
                samples++;
                if (loaded && samples >= S)risk = model.predict(history);
                records.push_back({ time,p,risk,true });
            }
            bool alert = false;
            for (int k = 0; k < O; k++)alert = alert || (samples >= S && risk[k] >= model.threshold[k]);
            bool shotNormal = level == 2 && !warned && time > 4 && alert && p.hit <= 0;
            bool shotHard = level == 3 && time >= 6;
            arrived = dist(p.pos, m.goal) <= 23;
            if (shotNormal || shotHard || (level == 2 && arrived)) {
                bool path = level == 2 && arrived;
                renderScene(scene, blur, m, records, path, level == 3 && p.drunk >= 70);
                beginShot();
                ClearBackground(BLACK);
                drawStreet(scene, blur, p, time, time, !path, true, .65f, true, loaded, risk, model.threshold, samples >= S);
                endShot(dir + (shotNormal ? "/02_play_normal_ai_warning.png" : shotHard ? "/03_play_hard_visual_fx.png" : "/04_play_path.png"));
                warned = warned || shotNormal;
                if (shotHard)break;
            }
            if (arrived)break;
        }
        if (level != 2)continue;
        if (!arrived) { cout << "Autopilot did not reach home\n"; break; }
        // 열쇠 미니게임 자동 조작: 열쇠 끝이 구멍 쪽으로 가도록 정밀 이동, 허용 범위 안이면 삽입
        stop(p);
        bool keyShot = false;
        for (int frame = 0; frame < 60 * 60 && !key.success; frame++) {
            Vector2 d{ key.hole.x - key.tip.x,key.hole.y - key.tip.y };
            Input in;
            in.x = fabsf(d.x) > 6 ? (d.x > 0 ? 1.f : -1.f) : 0;
            in.y = fabsf(d.y) > 6 ? (d.y > 0 ? 1.f : -1.f) : 0;
            in.run = true; // Shift = 정밀 이동
            bool insert = frame > 120 && frame % 20 == 0 && dist(key.tip, key.hole) <= 23 - 8 * p.drunk / 100;
            time += DT;
            keyStep(key, p, in, insert, DT);
            if (!keyShot && frame == 90) {
                beginShot();
                keyDraw(key, p);
                endShot(dir + "/05_key_minigame.png");
                keyShot = true;
            }
        }
        beginShot(); // 06 결과 화면
        ClearBackground(BLACK);
        drawStreet(scene, blur, p, time, time, false, false, .65f, true, loaded, { -1,-1,-1,-1 }, model.threshold, false);
        drawResult(key.success, p, time, key);
        endShot(dir + "/06_result_clear.png");
    }
    UnloadRenderTexture(scene);
    UnloadRenderTexture(blur);
    UnloadRenderTexture(shotTarget);
    return 0;
}
// ==================== 프로그램 진입점 ====================
int main(int argc, char** argv) { // C++ / 게임 또는 명령행 보조 모드 실행
    const string mode = argc > 1 ? argv[1] : "";
    if (mode == "--train") { // ML / 그래픽 없이 콘솔 학습
        trainModel();
        return 0;
    }
    if (mode == "--drift") { // 이동 모델 검증: 취기별 방향 오차 측정
        measureDrift();
        return 0;
    }
    if (mode == "--self-test")return runSelfTest();
    const bool offscreen = mode == "--preview-character" || mode == "--capture"; // 창을 숨기고 그림만 저장하는 모드
    if (offscreen) SetConfigFlags(FLAG_WINDOW_HIDDEN);
    InitWindow(W, H, KTITLE); // 게임 구현 / 창과 프레임 설정
    SetTargetFPS(60);
    loadTitleFont();
    loadCharacter();
    if (offscreen) {
        int code = mode == "--capture" ? captureScreens(argc > 2 ? argv[2] : "results/screenshots")
            : previewCharacterStates(argc > 2 ? argv[2] : "character-preview.png");
        if (characterLoaded)UnloadTexture(characterTexture);
        if (koreanLoaded) UnloadFont(koreanFont);
        CloseWindow();
        return code;
    }
    RenderTexture2D scene = LoadRenderTexture(W, H), blur = LoadRenderTexture(W / 3, H / 3); // 이미지 처리 / 화면 저장 및 보간
    SetTextureFilter(scene.texture, TEXTURE_FILTER_BILINEAR);
    SetTextureFilter(blur.texture, TEXTURE_FILTER_BILINEAR);
    RNN model; // RNN / 학습 모델 로드, 없으면 게임만 실행
    bool loaded = model.load("results/rnn.txt"), ai = loaded, fx = true, showPath = false, trainRequested = false;
    enum State { // 게임 구현 / 상태 전환
        MENU, PLAY, KEY, CLEAR, OVER
    };
    State state = MENU;
    int level = 2; // 게임 설정 / 초기 상태
    Map m = generate(level, gameRng);
    Player p = reset(m, level);
    KeyGame key;
    float time = 0, sink = 0, accumulator = 0;
    int tick = 0;
    bool pendingSpace = false, saved = true, aiStart = false;
    string id;
    vector<Record> records; // RNN / 시계열 버퍼 및 위험 점수 (-1은 예측 없음)
    Sequence history{};
    int samples = 0;
    Label risk{ -1,-1,-1,-1 };
    auto save = [&](const string& outcome) { // 파일 입출력 / 회차당 한 번 저장
        if (!saved) {
            if (records.empty() || records.back().t < time)records.push_back({ time,p,risk,ai });
            savePlay(id, records, m, p, level, aiStart, outcome, time, key.tries, key.t);
            saved = true;
        }
        };
    while (!WindowShouldClose()) { // 게임 구현 / 메인 반복문
        float dt = GetFrameTime(); // 수치해석 / 첫 프레임 정지 방지 및 시간 간격 제한
        if (dt <= 0)dt = DT;
        dt = min(dt, .05f);
        if (IsKeyPressed(KEY_V))fx = !fx; // 게임 구현 / 화면 효과, AI 경고, 경로 전환
        if (IsKeyPressed(KEY_A) && loaded) {
            ai = !ai;
        }
        if (IsKeyPressed(KEY_P))showPath = !showPath;
        if (IsKeyPressed(KEY_R)) { // 파일 입출력 / 중단된 플레이도 저장
            save("aborted");
            state = MENU;
            ShowCursor();
        }
        if (state == MENU && IsKeyPressed(KEY_T)) { // ML / 시작 화면 T키로 학습 모드 실행
            trainRequested = true;
            break;
        }
        if (state == MENU) { // 랜덤 / 새 회차마다 지도 및 기록 초기화
            int sel = IsKeyPressed(KEY_ONE) ? 1 : IsKeyPressed(KEY_TWO) ? 2 : IsKeyPressed(KEY_THREE) ? 3 : 0;
            if (sel) {
                level = sel;
                m = generate(level, gameRng);
                p = reset(m, level);
                key = {};
                time = sink = accumulator = 0;
                tick = samples = 0;
                pendingSpace = false;
                records.clear();
                history = {};
                risk = { -1,-1,-1,-1 };
                id = sessionId();
                saved = false;
                aiStart = ai;
                state = PLAY;
                records.push_back({ 0,p,risk,ai });
            }
        }
        Input in = keyboard(); // 게임 구현 / 키보드 입력
        if (state == PLAY) { // 적분 / 고정 시간 스텝 및 입력 버퍼
            accumulator += dt;
            pendingSpace = pendingSpace || in.wake;
            while (accumulator >= DT && state == PLAY) { // 적분 / 자동 학습과 동일한 60Hz 시뮬레이션
                accumulator -= DT;
                time += DT;
                in.wake = pendingSpace;
                pendingSpace = false;
                step(p, m, in, time, DT, gameRng);
                tick++;
                if (tick % 6 == 0) { // RNN / 10Hz 입력 갱신 및 위험 점수 기록
                    for (int i = 0; i < S - 1; i++)history[i] = history[i + 1];
                    history[S - 1] = features(p, m);
                    samples++;
                    if (loaded && samples >= S)risk = model.predict(history);
                    records.push_back({ time,p,risk,ai });
                }
                if (p.dead) { // 게임 구현 / 추락, 현관 도착, 제한 시간 판정
                    state = OVER;
                    sink = 0;
                    save("manhole");
                }
                else if (dist(p.pos, m.goal) <= 23) {
                    state = KEY; // 게임 구현 / 현관 도착 후 열쇠 미니게임 시작
                    risk = { -1,-1,-1,-1 }; // RNN / 열쇠 화면에서는 골목 위험 예측 중단
                    stop(p); // 게임 구현 / 추락, 현관 도착, 제한 시간 판정
                    HideCursor();
                    accumulator = 0;
                }
                else if (time >= 300) {
                    state = OVER;
                    sink = 1;
                    save("timeout");
                }
            }
        }
        else if (state == KEY) { // 게임 구현 / 열쇠 성공과 실패 화면 전환
            time += dt;
            keyStep(key, p, in, in.wake, dt); // 게임 구현 / 열쇠의 키보드 입력 및 삽입 판정
            if (records.empty() || time - records.back().t >= .1f)records.push_back({ time,p,risk,ai }); // 데이터 분석 / 미니게임 상태도 약 10Hz 기록
            if (time >= 300 && !key.success) { // 게임 구현 / 열쇠 성공과 실패 화면 전환
                state = OVER;
                sink = 1;
                ShowCursor();
                save("timeout");
            }
            else if (key.success) {
                state = CLEAR;
                ShowCursor();
                save("clear");
            }
        }
        else if (state == OVER)sink += dt;
        if (state != KEY)renderScene(scene, blur, m, records, showPath, state == PLAY && fx && p.drunk >= 70); // 지도를 텍스처에 먼저 그림
        BeginDrawing(); // 게임 구현 / 실제 화면 출력 시작
        ClearBackground(BLACK);
        if (state == KEY)keyDraw(key, p);
        else { // 추락 직후 0.8초 동안은 캐릭터가 작아지며 맨홀로 빠지는 애니메이션
            bool falling = state == OVER && p.dead && sink < .8f;
            drawStreet(scene, blur, p, time, falling ? time + sink : time, fx && state == PLAY, state != OVER || falling,
                falling ? .65f * (1 - sink / .8f) : .65f, ai, loaded, risk, model.threshold, samples >= S);
        }
        if (state == MENU)drawMenu(loaded, float(GetTime()));
        if (state == CLEAR || (state == OVER && sink >= .8f))drawResult(state == CLEAR, p, time, key);
        EndDrawing(); // 게임 구현 / 프레임 갱신
    }
    save("aborted"); // 파일 입출력 / 종료 시 저장 및 그래픽 자원 해제
    ShowCursor();
    UnloadRenderTexture(scene);
    UnloadRenderTexture(blur);
    if (koreanLoaded)UnloadFont(koreanFont);
    if (characterLoaded)UnloadTexture(characterTexture);
    CloseWindow(); // 파일 입출력 / 종료 시 저장 및 그래픽 자원 해제
    if (trainRequested)trainModel();
    return 0;
}
