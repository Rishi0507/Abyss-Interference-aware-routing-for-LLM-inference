package calibrate

import (
	"context"
	"fmt"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"
)

func TestReadsKVCapacityFromCacheConfigInfo(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		fmt.Fprintln(w, "# TYPE vllm:cache_config_info gauge")
		fmt.Fprintln(w, `vllm:cache_config_info{block_size="16",cache_dtype="auto",gpu_memory_utilization="0.9",num_gpu_blocks="25000"} 1.0`)
	}))
	defer srv.Close()
	if got := KVTokens(context.Background(), srv.URL); got != 400000 {
		t.Fatalf("kv tokens %d", got)
	}
}

func TestDecodeGapsUseOnlyTheFullBatchWindow(t *testing.T) {
	t0 := time.Unix(0, 0)
	stream := func(start time.Duration, n int, gap time.Duration) streamResult {
		var r streamResult
		for i := 0; i < n; i++ {
			r.stamps = append(r.stamps, t0.Add(start+time.Duration(i)*gap))
		}
		return r
	}
	early := stream(0, 40, 100*time.Millisecond)
	for i := 1; i < 20; i++ {
		early.stamps[i] = early.stamps[0].Add(time.Duration(i) * 10 * time.Millisecond)
	}
	late := stream(time.Second, 40, 100*time.Millisecond)
	gaps := fullBatchGaps([]streamResult{early, late})
	if len(gaps) != 2 {
		t.Fatalf("%d gaps", len(gaps))
	}
	for _, g := range gaps {
		if g < 0.09 || g > 0.11 {
			t.Fatalf("gap %.3f includes steps outside the full batch", g)
		}
	}
}
