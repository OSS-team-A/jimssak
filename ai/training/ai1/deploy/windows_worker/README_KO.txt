짐싹 AI 분석기 — 윈도우 GPU PC 설치 안내
===========================================

이 묶음은 짐싹 서비스의 "AI 분석기"입니다. 이 PC에서 켜 두면 백엔드 서버(EC2)에 새 분석 작업이
있는지 5초마다 물어보고, 있으면 영상을 받아 물건 인식(AI 1)과 크기 측정(AI 2)을 한 뒤 결과를
백엔드로 보냅니다. 이사 후 영상 비교 작업(이사 전·후 영상에서 같은 물건 찾기)도 같이 처리합니다. 이 PC 쪽에서 포트를 열거나 공유기를 설정할 필요는 없습니다(이 PC가 먼저 접속).


준비물
------
1. NVIDIA 그래픽카드 + 드라이버 (명령 프롬프트에서 nvidia-smi 가 실행되면 OK)
2. Python 3.12 (64-bit)
   - 없으면 https://www.python.org/downloads/ 에서 3.12.x Windows installer(64-bit) 설치
   - 설치 첫 화면 아래 "Add python.exe to PATH" 체크
3. 인터넷 (설치할 때 PyTorch 등 약 3GB를 내려받음, 실행 중에는 백엔드 접속용)
4. 디스크 여유 10GB 이상
5. 분석기 키 (백엔드 담당자에게 받기)


설치 (처음 한 번)
-----------------
1. 압축을 영어 경로에 풉니다. 예: C:\jimssak_ai
   (한글·띄어쓰기가 있는 경로는 피해 주세요)
2. setup.bat 더블클릭
   - Python 가상환경(.venv)을 만들고 PyTorch(GPU용)와 필요한 패키지를 설치한 뒤 점검까지 합니다
   - 10~30분 걸릴 수 있어요
   - 마지막에 "설치와 점검이 끝났습니다"가 나오면 성공
3. 같은 폴더의 worker.env 를 메모장으로 열어 아래 줄에 키를 넣고 저장
       ANALYSIS_WORKER_KEY=받은키
   (SERVER_URL 은 백엔드 주소. 기본값 https://api.kyooo.shop 이 맞는지 백엔드 담당자에게 확인)
4. selftest.bat 더블클릭 → "4 서버·키 ... 통과"가 나오면 키가 맞는 것


새 묶음으로 바꾸기 (이미 설치해 둔 PC)
-------------------------------------
예전 묶음이 C:\jimssak_ai 에 있다고 할 때:
1. 분석기를 멈춥니다: start.bat 창을 닫거나, 자동 시작으로 켰으면 stop.bat
2. 예전 폴더 이름을 바꿔 둡니다: C:\jimssak_ai → C:\jimssak_ai_old (문제 생기면 되돌리기용)
3. 새 zip을 풀고, 안에 있는 폴더를 예전과 똑같은 경로(C:\jimssak_ai)로 둡니다
   (경로가 같아야 4번에서 옮긴 .venv 가 그대로 동작해요)
4. 예전 폴더에서 두 가지를 새 폴더로 옮깁니다
   - worker.env (키가 들어 있음)
   - .venv 폴더 (설치된 패키지. 옮기면 setup.bat 을 다시 안 해도 됨)
5. selftest.bat → 모두 "통과"면 끝. 실패하면 setup.bat 을 한 번 실행한 뒤 다시 selftest.bat
6. start.bat (자동 시작을 쓰던 PC는 register_autostart.bat 을 한 번 더 실행)
되돌리기: 분석기를 멈추고 두 폴더 이름을 다시 바꾼 뒤 start.bat


시험 (작업 하나만)
------------------
1. 명령 프롬프트에서 이 폴더로 가서:  start.bat --once
2. 짐싹 앱에서 방 영상을 하나 올립니다
3. 창에 "sent completed"가 나오면 성공. 앱에서 물품 목록이 보이는지 확인
   ("no job waiting"이면 대기 작업이 없었던 것 → 영상을 올린 뒤 다시 실행)


계속 켜 두기
------------
- start.bat 더블클릭 → 창이 열린 채로 계속 돕니다(창을 닫거나 Ctrl+C 하면 멈춤)
- 분석기가 오류로 멈추면 30초 뒤 자동으로 다시 켭니다
- 로그: logs\worker-날짜.log
- 윈도우에 로그인할 때 자동으로 켜려면 register_autostart.bat (해제: unregister_autostart.bat)
  - 자동 시작으로 켠 것을 멈추기: stop.bat
- 절전 모드에 들어가면 분석이 멈춥니다. 설정 → 시스템 → 전원 → 절전 "안 함"으로 바꿔 주세요
- PC를 재부팅하면 로그인해야 자동 시작이 됩니다


점검 (문제가 있을 때)
--------------------
- selftest.bat : GPU, 파일, 모델 불러오기, 서버·키를 확인합니다. 작업을 가져가지는 않아요
- 영상 하나를 서버에 보내지 않고 끝까지 돌려 시간 재기:
      selftest.bat --video "C:\경로\방영상.mp4"
  합계가 600초(백엔드 제한)에 가까우면 알려 주세요
- 문제가 생기면 logs 폴더의 selftest-*.json, worker-*.log 를 AI 담당자에게 보내 주세요
  (worker.env 는 키가 들어 있으니 보내지 마세요)


알아 둘 점
----------
- GPU를 못 쓰면 CPU로 바꾸지 않고 멈춥니다(CPU는 느려서 백엔드 10분 제한에 걸림)
- 분석기 하나는 한 번에 영상 하나씩 처리합니다
- 같은 영상 파일(바이트까지 같은 파일)을 다시 올리면 cacheesults 에 저장해 둔 결과를 바로 보냅니다
  (끄기: worker.env 의 RESULT_CACHE=0. 새 묶음으로 바꾸면 예전 결과는 쓰지 않고 한 번 새로 분석)
- 그래픽카드가 오래된 모델이라 점검 1번(장치)에서 실패하면 worker.env 의 TORCH_VARIANT=cu126 으로
  바꾸고 setup.bat 을 다시 실행해 보세요
- 묶음 정보(코드 버전, 모델 출처, 파일 SHA-256): MANIFEST.json
- 사용한 모델: MANIFEST.json 의 ai1_models (세그멘테이션 모델 출처·SHA-256) + 재식별(DINOv2 ViT-B + 학습 헤드),
  AI 2 = Depth Anything V2 Metric Indoor Small (Apache-2.0)
