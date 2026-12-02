package loadgen

import (
	"context"
	"fmt"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/Rishi0507/Abyss-Interference-aware-routing-for-LLM-inference/internal/workload"
)

func TestAbandonsRequestsWithoutFirstToken(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		select {
		case <-r.Context().Done():
		case <-time.After(1500 * time.Millisecond):
		}
	}))
	defer srv.Close()
	w := &workload.Workload{BlockTokens: 16, Items: []workload.Item{{Input: 40, Output: 4}}}
	cfg := Config{Target: srv.URL, SLO: workload.SLO{TTFTBase: 0.05, TPOT: 1}, AbandonFactor: 2, AbandonFloor: 0.1}
	start := time.Now()
	rep, err := Run(context.Background(), cfg, w)
	if err != nil {
		t.Fatal(err)
	}
	if rep.TimedOut != 1 || rep.Failed != 0 || rep.Good != 0 {
		t.Fatalf("timed out %d failed %d good %d", rep.TimedOut, rep.Failed, rep.Good)
	}
	if time.Since(start) > time.Second {
		t.Fatalf("abandonment took %s", time.Since(start))
	}
}

func TestCountsTokensFromUsage(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		fl := w.(http.Flusher)
		for i := 0; i < 3; i++ {
			fmt.Fprintf(w, "data: {\"choices\":[{\"delta\":{\"content\":\"ab\"}}]}\n\n")
			fl.Flush()
			time.Sleep(10 * time.Millisecond)
		}
		fmt.Fprintf(w, "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":40,\"completion_tokens\":6}}\n\ndata: [DONE]\n\n")
	}))
	defer srv.Close()
	w := &workload.Workload{BlockTokens: 16, Items: []workload.Item{{Input: 40, Output: 6}}}
	rep, err := Run(context.Background(), Config{Target: srv.URL, SLO: workload.SLO{TTFTBase: 5, TPOT: 1}}, w)
	if err != nil {
		t.Fatal(err)
	}
	r := rep.Results[0]
	if r.Tokens != 6 || r.Prompt != 40 || r.Input != 40 || rep.Good != 1 {
		t.Fatalf("tokens %d prompt %d input %d good %d", r.Tokens, r.Prompt, r.Input, rep.Good)
	}
	if r.TPOT <= 0 || r.TPOT > 0.01 {
		t.Fatalf("tpot %.4f over 5 intervals", r.TPOT)
	}
}
