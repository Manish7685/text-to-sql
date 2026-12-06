import { useDatabases } from '../hooks/useDatabases'
import { useModels } from '../hooks/useModels'
import { QueryView } from '../views/QueryView'

export function QueryHarness({ onChanged = () => {} }: { onChanged?: () => void }) {
  const dbs = useDatabases()
  const models = useModels()
  return (
    <QueryView
      databases={dbs.state}
      reloadDatabases={dbs.reload}
      models={models.state}
      onServerStateChanged={() => {
        onChanged()
        models.reload()
      }}
    />
  )
}
