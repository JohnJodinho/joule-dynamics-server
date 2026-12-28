-- Stage 2 Phase 11, DAT-10: explicit deny policy for anon on alert_subscriptions.
--
-- RLS is on with zero policies, so anon already cannot read or insert.
-- This policy writes the denial down instead of relying on zero policies.
-- The backend uses the service role client, which bypasses RLS, so
-- subscription creation and confirmation keep working.

CREATE POLICY alert_subscriptions_deny_anon
  ON public.alert_subscriptions
  FOR ALL TO anon
  USING (false)
  WITH CHECK (false);
