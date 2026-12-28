-- A user may move a low-fit rejection back to the review queue (`proposed`). Every other decision stays final.
DROP TRIGGER trg_leads_decision_final;
CREATE TRIGGER trg_leads_decision_final BEFORE UPDATE OF status ON leads
WHEN OLD.status IN ('accepted','rejected','expired') AND NEW.status IS NOT OLD.status
  AND NOT (OLD.status='rejected' AND NEW.status='proposed')
BEGIN SELECT RAISE(ABORT,'lead decision is final'); END;
