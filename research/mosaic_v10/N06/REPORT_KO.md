# M10-N06 · schedule reduced clouds with GPU persistence and transactional publication

입력은 이미 축소한 좌표다. 거리 계산 뒤 간선 길이 순서로 성분을 합치고 삼각형 경계의 최고 비트를 GF(2)에서 소거한다. 55개 간선까지 한 워드에 담는다. 위상은 성분별 최소 점수 대표와 추가 경로 수만 정한다. 경로 수가 용량을 넘으면 기권한다.

기존 weaveode.topology.vietoris_rips_persistence의 최대 지속 구간과 GPU 차이는 5e-16 이내였다. 같은 반경 근방에서 long double과 GPU 반올림이 달라지는 경우는 미검증이다. 거절 시 별도 trial만 변하며 외부 솔버의 승인과 잔차가 모두 필요하다. 검토 결과 같은 스트림에서 관측과 반영 사이 trial 불변이 필요하다. 대규모 자동 투영, Sobol 대비 우월성 및 실전 추적 성능은 미검증이다.
