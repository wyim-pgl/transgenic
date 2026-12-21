# GMAP과 ALLHiC에 넣는 두 GFF3

**`reference.gff3`에는 기증종의 유전자 위치가 있고, `gmap.gff3`에는 그 유전자를 타깃에 옮긴 좌표가 있다.** 타깃의 참조 주석은 위치를 찾거나 대응표를 만드는 데 쓰지 않는다. 채점할 때만 불러온다.

## 1. 기증종의 유전자와 CDS를 짝짓는다

[기증종 목록](sources.tsv)의 각 자료에는 게놈과 주석 판본이 적혀 있다. [22개 원본의 SHA-256](donor_files.sha256)을 확인한다. 예시는 *Vitis vinifera*의 CDS(단백질 코딩 서열)를 *Vitis piasezkii*로 옮기는 경우다. [자료 준비 코드](donors.py)는 기증 유전자마다 가장 긴 CDS 한 개를 고르고, 길이가 같으면 ID 순으로 정한다.

아래 명령은 `donors.py`, `sources.tsv`, `donor_files.sha256`과 `raw/<donor>/`에 있는 원본 파일을 사용한다. [원본 수집 코드](download_donors.sh)의 저장 위치는 실행 환경에 맞춰 정한다. 단계마다 새 작업 폴더를 사용한다.

```bash
set -euo pipefail
sha256sum -c donor_files.sha256
python3 -B donors.py . Vvi Vvi
test "$(grep -c '^>' Vvi/reference.cds.fasta)" -eq 25029
test "$(awk -F '\t' '$3=="gene"{n++} END{print n}' Vvi/reference.gff3)" -eq 25029
```

- `reference.cds.fasta`의 이름과 `reference.gff3`의 gene 행의 `Name`을 일치시켰다. `crosswalk.tsv`에서 새 ID, 기증 유전자, 원래 CDS ID와 염기 서열 해시를 추적할 수 있다. 같은 서열을 가진 서로 다른 기증 유전자는 유지한다. [기증종별 집계](donors.tsv)
- 원본 GFF를 보존하고 대응표에는 gene 행만 쓴다. 포도와 *Carex rostrata*의 일부 CDS에는 원본에서 명시한 시작 phase(첫 코돈이 시작하기 전의 염기 수)를 적용했다. 잔디는 제공된 CDS가 exon을 이은 서열에 들어 있는 경우를 따로 집계했다.
- *Cyperus esculentus*는 [PGDD 2.0](https://plantgenome.uga.edu/genome/Cypes)의 CDS와 단백질을 대조하고 gene 단위 위치 표에서 GFF3를 만들었다. 원래 exon 주석이 있는 기증종과 구분해 보조 비교에만 포함했다.

## 2. 타깃 염색체에 매핑한다

[고정된 핵 염색체](../../manifest/assemblies.tsv) FASTA를 `target.fa`로 준비한다. GMAP 2025-07-31, Perl, [고정한 ALLHiC 스크립트](https://github.com/tangerzhang/ALLHiC/blob/4710d96b2872468dd0440798e7c793896503a936/scripts/gmap2AlleleTable.pl)를 사용한다. 다음은 [인덱스 생성](index.sbatch)과 [매핑](map.sbatch)에서 컨테이너 내부 경로를 상대 경로로 바꾼 예다.

```bash
set -euo pipefail
echo 'b5dec998682550e3cc231ace4c0893109d090a89d0ebcf540e1a9d4b33065a73  gmap2AlleleTable.pl' | sha256sum -c -
mkdir index
gmap_build -D "$PWD/index" -d DB target.fa > build.out 2> build.log
for n in 1 2 3 4
do
    mkdir "paths_$n"
    (
        cd "paths_$n"
        gmap -D "$PWD/../index" -d DB -t 8 -f 2 -n "$n" --ordered \
            ../Vvi/reference.cds.fasta > gmap.gff3 2> gmap.log
        perl ../gmap2AlleleTable.pl ../Vvi/reference.gff3 > allele.out 2> allele.err
        grep -F 'Processed 25029 queries' gmap.log
        test -s gmap.gff3 && test -s Allele.ctg.table && test ! -s allele.err
        sha256sum gmap.gff3 Allele.ctg.table gmap.log > results.sha256
    )
done
```

`-n 1`은 한 위치를 허용하고 GMAP의 chimeric alignment(떨어진 두 영역을 잇는 정렬)를 보고하지 않는다. 2, 3, 4는 여러 위치를 허용한 별도 조건이다. 같은 경로 수에서 기증종을 바꾼 비교와 구분한다.

## 3. 대응표와 구조 정확도를 따로 확인한다

[ALLHiC 절차](https://github.com/tangerzhang/ALLHiC/wiki/ALLHiC%3A-identify-allelic-contigs)의 [Perl 명령](https://github.com/tangerzhang/ALLHiC/issues/16)은 현재 폴더의 `gmap.gff3`를 읽는다. 인자에는 기증종의 `reference.gff3`가 필요하다. `Allele.ctg.table`의 기증 염색체 및 시작 위치와 타깃 서열 이름의 집합을 두 원본에서 [별도로 다시 계산](mapped.py)한다. 같은 기증 위치에 여러 유전자가 있어도 각 행의 출현 횟수를 확인한다. 같은 염색체 위에 여러 위치가 있으면 타깃 서열 ID는 하나다.

출력의 exon 번호가 이어지지 않거나 mRNA 범위와 exon 양 끝이 다르면 [해당 질의를 다시 추출](replay.py)해서 [동일한 조건으로 재매핑](recheck.sbatch)한다. 각 질의에 속한 모든 GFF3 레코드와 순서를 대조한다. 검증을 통과한 출력 좌표를 임의로 바꾸지 않는다.

[구조 채점](score_gmap.py)은 매핑된 타깃의 염색체, 가닥, 모든 CDS 경계가 일치하는 구조를 센다. 같은 구조를 여러 유전자가 예측해도 한 번 센다. 매핑된 exon 전체를 CDS로 간주한 비교는 따로 기록한다. [단백질 비교](quality_registry.py)는 한 위치 조건에서 나온 원래 CDS만 대상으로 한다. 네 종의 염색체와 1 Mb 구간 순서, 10,000회 짝지은 재표본 추출을 [기존 97개 비교](../../results/README.md)와 일치시켰다. 타깃이 염색체 단위로 조립되어 있어 대응표로 실제 대립유전자 관계나 Hi-C 조립 정확도를 판정하지 않는다.
